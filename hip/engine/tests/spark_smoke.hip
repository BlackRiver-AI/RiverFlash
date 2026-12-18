// Numerical validation of the RiverFlash HIP Spark sparse attention port:
//   * factor fitting + K projection (reblock_project) against CPU
//   * reblock permutation invariants
//   * route (score_keys + select_keys) against CPU scoring on device buffers
//   * exact sparse/dense attention against a CPU reference implementing the
//     upstream mma_int8 Spark semantics on device-quantized buffers
//   * full run_spark_ordered wiring
#include "kernels/attn/phases.h"
#include "kernels/attn/spark/buffers.h"
#include "kernels/attn/spark/reblock.h"
#include "kernels/attn/spark/reblock_project.h"

#include <hip/hip_bf16.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

using namespace tela::attn;

static void check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP error in %s: %s\n", what, hipGetErrorString(e));
    std::exit(2);
  }
}

static float bf16_round_host(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7f800000u) == 0x7f800000u) return f;
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  u &= 0xffff0000u;
  float r;
  std::memcpy(&r, &u, 4);
  return r;
}

template <class T>
static std::vector<T> d2h(const T* d, std::size_t n) {
  std::vector<T> h(n);
  if (n) check(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost), "copy d2h");
  return h;
}

static int permute_dim_host(int d) {
  const int chunk = d >> 5, rem = d & 31, half = rem >> 4, r2 = rem & 15;
  return chunk * 32 + 8 * (r2 >> 2) + 4 * half + (r2 & 3);
}

static int slot_of_host(int key) {
  return 16 * (key >> 4) + 8 * ((key >> 1) & 1) + 4 * ((key >> 3) & 1) + 2 * ((key >> 2) & 1) + (key & 1);
}
static int key_of_host(int slot) {
  return 16 * (slot >> 4) + 4 * ((slot & 7) >> 1) + 2 * ((slot >> 3) & 1) + (slot & 1);
}

static int to_int8_host(float x, float inv) {
  const int q = int(std::nearbyint(x * inv));
  return std::max(-127, std::min(127, q));
}

static uint16_t ordered_half(float f) {
  const _Float16 h = static_cast<_Float16>(f);
  uint16_t u;
  std::memcpy(&u, &h, 2);
  return (u & 0x8000u) ? uint16_t(~u) : uint16_t(u ^ 0x8000u);
}

static int map_row_host(int t, const int32_t* perm, const int32_t* order, int rows, int video_tokens, int head) {
  const int s = t < video_tokens ? perm[std::size_t(head) * video_tokens + t] : t;
  return order ? order[std::size_t(head) * rows + s] : s;
}

// ---- CPU norm + RoPE (matches the H3 dense/Spark reference in attn_smoke) ----
static void norm_rope_row_cpu(const __hip_bfloat16* row, const std::vector<__hip_bfloat16>& norm,
                              const std::vector<__hip_bfloat16>& rope, float eps, int e, float (&out)[128]) {
  float normed[128];
  float ss = 0.0f;
  for (int i = 0; i < 128; ++i) {
    const float v = static_cast<float>(row[i]);
    ss += v * v;
  }
  const float r = 1.0f / std::sqrt(ss / 128.0f + eps);
  for (int i = 0; i < 128; ++i) normed[i] = static_cast<float>(row[i]) * r * static_cast<float>(norm[i]);
  for (int lane = 0; lane < 32; ++lane) {
    if (lane >= 24) {
      for (int i = 0; i < 4; ++i) out[4 * lane + i] = normed[4 * lane + i];
      continue;
    }
    const int partner = lane < 12 ? lane + 12 : lane - 12;
    const int rope_off = e * 192 + 16 * (lane % 12);
    const uint32_t* words = reinterpret_cast<const uint32_t*>(rope.data() + rope_off);
    const bool is_low = lane < 12;
    const int widx[4] = {is_low ? 0 : 1, is_low ? 2 : 3, is_low ? 4 : 5, is_low ? 6 : 7};
    for (int i = 0; i < 4; ++i) {
      const uint32_t word = words[widx[i]];
      uint32_t lo = word << 16, hi = word & 0xffff0000u;
      float a, b;
      std::memcpy(&a, &lo, 4);
      std::memcpy(&b, &hi, 4);
      const float ni = normed[4 * lane + i];
      const float mi = normed[4 * partner + i];
      out[4 * lane + i] = is_low ? a * ni + b * mi : a * mi + b * ni;
    }
  }
}

// ---- factor + projection CPU reference ----
static void test_factor_project(hipStream_t stream, std::mt19937& rng) {
  constexpr int V = 1088, H = 2, D = 128;
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  const int width = H * D;
  std::vector<__hip_bfloat16> q(std::size_t(V) * width), k(std::size_t(V) * width);
  for (auto& x : q) x = __hip_bfloat16(dist(rng));
  for (auto& x : k) x = __hip_bfloat16(dist(rng));
  __hip_bfloat16 *dq, *dk, *dfactor, *dkp;
  float* dnorms;
  check(hipMalloc(&dq, q.size() * 2), "malloc dq");
  check(hipMalloc(&dk, k.size() * 2), "malloc dk");
  check(hipMalloc(&dfactor, std::size_t(H) * D * D * 2), "malloc factor");
  check(hipMalloc(&dkp, std::size_t(H) * V * D * 2), "malloc kp");
  check(hipMalloc(&dnorms, std::size_t(H) * V * 4), "malloc norms");
  check(hipMemcpy(dq, q.data(), q.size() * 2, hipMemcpyHostToDevice), "copy dq");
  check(hipMemcpy(dk, k.data(), k.size() * 2, hipMemcpyHostToDevice), "copy dk");

  std::vector<int32_t> order(std::size_t(H) * V);
  for (int h = 0; h < H; ++h)
    for (int r = 0; r < V; ++r) order[std::size_t(h) * V + r] = r;
  const std::vector<int32_t> samples = hilbert_samples({1, 1, V});
  if (int(samples.size()) != V / 64) {
    std::fprintf(stderr, "hilbert sample count %zu\n", samples.size());
    std::exit(1);
  }
  int32_t *dsamples, *dorder;
  check(hipMalloc(&dsamples, samples.size() * 4), "malloc samples");
  check(hipMemcpy(dsamples, samples.data(), samples.size() * 4, hipMemcpyHostToDevice), "copy samples");
  check(hipMalloc(&dorder, order.size() * 4), "malloc dorder");
  check(hipMemcpy(dorder, order.data(), order.size() * 4, hipMemcpyHostToDevice), "copy dorder");
  Source src{};
  src.q = dq;
  src.k = dk;
  src.v = dk;
  src.row_stride = width;
  src.kv_row_stride = width;
  src.head_stride = D;
  src.input = Input::normed;
  src.queries = V;
  const Domain domain{.rows = dorder, .samples = dsamples, .video_tokens = V, .heads = H};
  fit_factor(src, domain, dfactor, stream);
  detail::launch_project(false, src, nullptr, nullptr, domain, dfactor, dkp, dnorms, stream);
  check(hipDeviceSynchronize(), "factor/project sync");
  auto factor_h = d2h(dfactor, std::size_t(H) * D * D);
  auto kp_h = d2h(dkp, std::size_t(H) * V * D);
  auto norms_h = d2h(dnorms, std::size_t(H) * V);

  double factor_max_diff = 0.0, kp_max_diff = 0.0, norm_max_rel = 0.0;
  for (int h = 0; h < H; ++h) {
    const int count = int(samples.size());
    float mean[D] = {};
    std::vector<float> gram(D * D, 0.f);
    for (int s = 0; s < count; ++s) {
      const int e = domain.rows[samples[s]];
      const __hip_bfloat16* row = q.data() + std::size_t(e) * width + h * D;
      for (int d = 0; d < D; ++d) mean[d] += static_cast<float>(row[d]);
    }
    for (int d = 0; d < D; ++d) mean[d] /= float(count);
    for (int s = 0; s < count; ++s) {
      const int e = domain.rows[samples[s]];
      const __hip_bfloat16* row = q.data() + std::size_t(e) * width + h * D;
      for (int i = 0; i < D; ++i) {
        const float xi = static_cast<float>(row[i]);
        for (int j = 0; j <= i; ++j) gram[i * D + j] += xi * static_cast<float>(row[j]);
      }
    }
    for (int i = 0; i < D; ++i)
      for (int j = 0; j <= i; ++j)
        gram[i * D + j] = gram[i * D + j] / float(count) - mean[i] * mean[j];
    float trace = 0.f;
    for (int i = 0; i < D; ++i) {
      gram[i * D + i] = std::max(gram[i * D + i], 0.f);
      trace += gram[i * D + i];
    }
    const float ridge = std::max(1e-3f * (trace / float(D)), 1e-6f);
    for (int i = 0; i < D; ++i) gram[i * D + i] += ridge;
    std::vector<float> L(D * D, 0.f);
    for (int j = 0; j < D; ++j) {
      for (int i = j; i < D; ++i) {
        float s = gram[i * D + j];
        for (int k = 0; k < j; ++k) s -= L[i * D + k] * L[j * D + k];
        if (i == j) L[i * D + j] = std::sqrt(std::max(s, 1e-12f));
        else L[i * D + j] = s / L[j * D + j];
      }
    }
    for (int row = 0; row < D; ++row)
      for (int col = 0; col < D; ++col) {
        const float got = static_cast<float>(factor_h[(std::size_t(h) * D + row) * D + col]);
        const float ref = col <= row ? L[row * D + col] : 0.f;
        factor_max_diff = std::max(factor_max_diff, double(std::abs(got - ref)));
      }
    // bf16-rounded factor values as used by the projection kernel
    std::vector<float> Lbf(D * D);
    for (int i = 0; i < D * D; ++i) Lbf[i] = bf16_round_host(L[i]);
    for (int t = 0; t < V; ++t) {
      const __hip_bfloat16* krow = k.data() + std::size_t(t) * width + h * D;
      const __hip_bfloat16* kgot = kp_h.data() + (std::size_t(h) * V + t) * D;
      float norm = 0.f;
      for (int col = 0; col < D; ++col) {
        float acc = 0.f;
        for (int row = 0; row < D; ++row) acc += static_cast<float>(krow[row]) * Lbf[row * D + col];
        const float expv = bf16_round_host(acc);
        const float got = static_cast<float>(kgot[col]);
        kp_max_diff = std::max(kp_max_diff, double(std::abs(got - expv)));
        const float g2 = got * got;
        norm += g2;
      }
      norm_max_rel = std::max(norm_max_rel, double(std::abs(norms_h[std::size_t(h) * V + t] - norm)) /
                                            std::max(1.0, double(std::abs(norm))));
    }
  }
  std::printf("reblock factor/project: factor_max_diff=%.6g kp_max_diff=%.6g norm_max_rel=%.6g\n",
              factor_max_diff, kp_max_diff, norm_max_rel);
  if (factor_max_diff > 3e-2 || kp_max_diff > 8e-2 || norm_max_rel > 2e-3) {
    std::fprintf(stderr, "factor/project FAILED\n");
    std::exit(1);
  }
  hipFree(dq); hipFree(dk); hipFree(dfactor); hipFree(dkp); hipFree(dnorms); hipFree(dsamples); hipFree(dorder);
}

// ---- CPU exact oracle for the upstream mma_int8 Spark path ----
struct HostSpark {
  spark::Dims dims;
  int heads, rows, video_tokens, queries, out_heads;
  std::vector<int8_t> q;
  std::vector<float> q_scale;
  std::vector<int8_t> k;
  std::vector<float2> k_scale;
  std::vector<int8_t> v_t;
  std::vector<float> v_scale;
  std::vector<int8_t> summary_k;
  std::vector<float2> summary_scale;
  std::vector<int8_t> summary_v;
  std::vector<uint16_t> keys;
  std::vector<int32_t> key_count;
  std::vector<uint32_t> unrouted;
  std::vector<int32_t> qperm, order;
};

static std::vector<float> exact_oracle_head(const HostSpark& hs, int h) {
  const int rows = hs.rows, tiles = hs.dims.tiles, padded = hs.dims.padded;
  const int video_tokens = hs.video_tokens, queries = hs.queries;
  const int sink_first = hs.dims.sink_first, head_dim = 128, tile = 64;
  const int words = (tiles + 31) >> 5;
  const int groups = padded / tile;
  std::vector<float> out(std::size_t(queries) * hs.out_heads * head_dim, 0.f);

  auto permute_dim = [](int d) { return permute_dim_host(d); };
  auto get_q = [&](int row, int dim) { return float(hs.q[(std::size_t(h) * rows + row) * head_dim + dim]); };
  auto map_row = [&](int t) { return map_row_host(t, hs.qperm.data(), hs.order.data(), rows, video_tokens, h); };

  std::vector<int> valid_qrows;
  for (int qb = 0; qb < tiles; ++qb) {
    const int qbase = qb * tile;
    const int nrows = std::min(tile, rows - qbase);
    if (nrows <= 0) continue;
    std::vector<int> q_dots(std::size_t(nrows) * head_dim);
    std::vector<float> qscale(nrows);
    for (int r = 0; r < nrows; ++r) {
      const int row = qbase + r;
      qscale[r] = hs.q_scale[std::size_t(h) * rows + row];
      for (int d = 0; d < head_dim; ++d) q_dots[std::size_t(r) * head_dim + d] = int(hs.q[(std::size_t(h) * rows + row) * head_dim + d]);
    }
    const bool dense_query = qb >= sink_first;
    struct Job { int kind, arg; uint64_t mask; bool guarded; };
    std::vector<Job> jobs;
    if (dense_query) {
      for (int kb = 0; kb < tiles; ++kb) jobs.push_back({0, kb, 0, false});
    } else {
      const std::size_t qs = std::size_t(h) * tiles + qb;
      const int nk = hs.key_count[qs];
      const uint16_t* my_keys = hs.keys.data() + qs * tiles;
      for (int ki = 0; ki < nk; ++ki) jobs.push_back({0, int(my_keys[ki]), 0, false});
      const uint32_t* my_bits = hs.unrouted.data() + qs * words;
      for (int g = 0; g < groups; ++g) {
        const uint32_t b0 = (2 * g < words) ? my_bits[2 * g] : 0u;
        const uint32_t b1 = (2 * g + 1 < words) ? my_bits[2 * g + 1] : 0u;
        const uint64_t mask = uint64_t(b0) | (uint64_t(b1) << 32);
        if (mask) jobs.push_back({1, g, mask, true});
      }
    }

    // Per-warp state: upstream skips a tile for a warp when no row in that
    // 16-query warp needs PV (bmax > m + pv_tau).
    std::vector<float> m(nrows, -3.0e38f), l(nrows, 0.f), c(nrows, -3.0e38f);
    std::vector<double> o(std::size_t(nrows) * head_dim, 0.0);
    for (const Job& job : jobs) {
      std::vector<float> row_need_score(nrows), row_bmax(nrows);
      std::vector<unsigned char> row_has(nrows, 0), row_need(nrows, 0);
      // For each row, gather tile data lazily via lambda.
      auto load_tile = [&](int kind, int arg, uint64_t mask, uint64_t& live_mask_out) {
        // no persistent storage needed; helper below accesses buffers directly
        (void)kind; (void)arg; (void)mask; (void)live_mask_out;
      };
      (void)load_tile;
      // prepare tile arrays (logical key order)
      std::vector<int8_t> ktile(tile * head_dim);
      std::vector<float> ksc(tile), kof(tile);
      std::vector<int8_t> vtile(head_dim * tile);
      std::vector<unsigned char> klive(tile, 1);
      uint64_t mask = job.mask;
      if (job.kind == 0) {
        const std::size_t b = std::size_t(h) * tiles + job.arg;
        for (int s = 0; s < tile; ++s) {
          const int p = slot_of_host(s);
          std::memcpy(&ktile[std::size_t(s) * head_dim], &hs.k[(b * tile + p) * head_dim], head_dim);
          const float2 sc = hs.k_scale[b * tile + p];
          ksc[s] = sc.x; kof[s] = sc.y;
        }
        for (int d = 0; d < head_dim; ++d)
          std::memcpy(&vtile[std::size_t(d) * tile], &hs.v_t[(b * head_dim + d) * tile], tile);
      } else {
        const std::size_t g = std::size_t(job.arg);
        for (int s = 0; s < tile; ++s) {
          const bool live = ((mask >> s) & 1ull) && (int(g) * tile + s < tiles);
          klive[s] = live ? 1 : 0;
          if (live) {
            const int p = slot_of_host(s);
            const std::size_t row = std::size_t(h) * padded + g * tile + p;
            std::memcpy(&ktile[std::size_t(s) * head_dim], &hs.summary_k[row * head_dim], head_dim);
            const float2 sc = hs.summary_scale[row];
            ksc[s] = sc.x; kof[s] = sc.y;
          } else {
            std::memset(&ktile[std::size_t(s) * head_dim], 0, head_dim);
            ksc[s] = 0.f; kof[s] = -3.0e38f;
          }
        }
        for (int d = 0; d < head_dim; ++d)
          std::memcpy(&vtile[std::size_t(d) * tile],
                      &hs.summary_v[((std::size_t(h) * groups + g) * head_dim + d) * tile], tile);
      }

      auto score_row = [&](int r, int s) -> float {
        if (job.guarded && !klive[s]) return -3.0e38f;
        int acc = 0;
        const int* qr = &q_dots[std::size_t(r) * head_dim];
        const int8_t* kr = &ktile[std::size_t(s) * head_dim];
        for (int d = 0; d < head_dim; ++d) acc += qr[d] * int(kr[d]);
        const float qsc = qscale[r] * 0.08838834764831845f * 1.4426950408889634f;
        return float(acc) * qsc * ksc[s] + kof[s];
      };

      for (int w = 0; w < 4; ++w) {
        const int r0 = w * 16, r1 = std::min(nrows, r0 + 16);
        if (r0 >= r1) continue;
        bool warp_need = false;
        for (int r = r0; r < r1; ++r) {
          float bmax;
          bool has;
          bmax = m[r] - 20.f;
          has = !job.guarded;
          for (int s = 0; s < tile; ++s) {
            if (job.guarded && !klive[s]) continue;
            const float sc = score_row(r, s);
            if (!job.guarded) {
              bmax = std::max(bmax, sc);
            } else if (sc > -1.0e37f) {
              has = true;
              bmax = std::max(bmax, sc);
            }
          }
          const bool need = (!job.guarded || has) && (bmax > m[r] - 11.0f);
          row_bmax[r] = bmax;
          row_has[r] = has ? 1 : 0;
          row_need[r] = need ? 1 : 0;
          if (need) warp_need = true;
        }
        if (!warp_need) continue;
        std::vector<unsigned char> qcode(tile);
        for (int r = r0; r < r1; ++r) {
          float bmax = row_bmax[r];
          const bool has = row_has[r] != 0;
          if (job.guarded && !has) bmax = c[r];
          const float alpha = std::exp2(c[r] - bmax);
          const float m_new = std::max(m[r], bmax);
          const float ref = (job.guarded && !has) ? -3.0e38f : (7.99435344f - bmax);
          uint32_t sumq = 0;
          for (int s = 0; s < tile; ++s) {
            unsigned q = 0;
            if (!(job.guarded && !klive[s])) {
              const float e = std::exp2(score_row(r, s) + ref);
              int qi = int(std::nearbyint(e));
              qi = std::max(0, std::min(255, qi));
              q = unsigned(qi);
            }
            qcode[s] = static_cast<unsigned char>(q);
            sumq += q;
          }
          l[r] = l[r] * alpha + float(sumq);
          c[r] = bmax;
          m[r] = m_new;
          double* orow = &o[std::size_t(r) * head_dim];
          for (int d = 0; d < head_dim; ++d) {
            int acc = 0;
            const int8_t* vr = &vtile[std::size_t(d) * tile];
            for (int s = 0; s < tile; ++s) acc += int(qcode[s]) * int(vr[s]);
            orow[d] = orow[d] * double(alpha) + double(acc);
          }
        }
      }
    }
    for (int r = 0; r < nrows; ++r) {
      const int qpos = qbase + r;
      const int e = map_row(qpos);
      if (e < 0 || e >= queries) continue;
      const float inv = 1.0f / std::max(l[r], 1e-30f);
      for (int d = 0; d < head_dim; ++d) {
        const float y = float(o[std::size_t(r) * head_dim + d]) * inv * hs.v_scale[std::size_t(h) * head_dim + d];
        out[(std::size_t(e) * hs.out_heads + h) * head_dim + d] = y;
      }
    }
  }
  return out;
}

static void test_reblock_clusters(hipStream_t stream, std::mt19937& rng) {
  constexpr int V = 1088, H = 1, D = 128;
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  const int width = H * D;
  std::vector<__hip_bfloat16> q(std::size_t(V) * width), k(std::size_t(V) * width);
  for (auto& x : q) x = __hip_bfloat16(dist(rng));
  for (int r = 0; r < V; ++r) {
    const float sign = r < V / 2 ? 1.f : -1.f;
    for (int d = 0; d < D; ++d) k[std::size_t(r) * width + d] = __hip_bfloat16(d == 0 ? sign : 0.f);
  }
  __hip_bfloat16 *dq, *dk;
  check(hipMalloc(&dq, q.size() * 2), "malloc dq");
  check(hipMalloc(&dk, k.size() * 2), "malloc dk");
  check(hipMemcpy(dq, q.data(), q.size() * 2, hipMemcpyHostToDevice), "copy dq");
  check(hipMemcpy(dk, k.data(), k.size() * 2, hipMemcpyHostToDevice), "copy dk");
  std::vector<int32_t> order(V);
  std::iota(order.begin(), order.end(), 0);
  auto samples = hilbert_samples({1, 1, V});
  int32_t *dsamples, *dorder, *dperm;
  check(hipMalloc(&dsamples, samples.size() * 4), "malloc samples");
  check(hipMalloc(&dorder, V * 4), "malloc dorder");
  check(hipMalloc(&dperm, V * 4), "malloc dperm");
  check(hipMemcpy(dsamples, samples.data(), samples.size() * 4, hipMemcpyHostToDevice), "copy samples");
  check(hipMemcpy(dorder, order.data(), V * 4, hipMemcpyHostToDevice), "copy dorder");
  Source src{};
  src.q = dq; src.k = dk; src.v = dk;
  src.row_stride = width; src.kv_row_stride = width; src.head_stride = D;
  src.input = Input::normed; src.queries = V;
  Domain domain{.rows = dorder, .samples = dsamples, .video_tokens = V, .heads = H};
  void* ws;
  check(hipMalloc(&ws, reblock_bytes(V, H)), "malloc reblock ws");
  reblock(src, domain, nullptr, ws, dperm, dperm, stream);
  check(hipDeviceSynchronize(), "reblock cluster sync");
  auto perm = d2h(dperm, V);
  int transitions = 0;
  for (int i = 1; i < V; ++i)
    if ((perm[i] < V / 2) != (perm[i - 1] < V / 2)) ++transitions;
  std::printf("reblock cluster separation transitions: %d (expect <=1)\n", transitions);
  if (transitions > 1) {
    std::fprintf(stderr, "reblock score_tile cluster routing FAILED\n");
    std::exit(1);
  }
  hipFree(dq); hipFree(dk); hipFree(dsamples); hipFree(dorder); hipFree(dperm); hipFree(ws);
}

static void test_reblock_large(hipStream_t stream, std::mt19937& rng) {
  constexpr int V = 8580, H = 2, D = 128;
  const int width = H * D;
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  std::vector<__hip_bfloat16> q(std::size_t(V) * width), k(std::size_t(V) * width);
  for (auto& x : q) x = __hip_bfloat16(dist(rng));
  for (auto& x : k) x = __hip_bfloat16(dist(rng));
  __hip_bfloat16 *dq, *dk;
  check(hipMalloc(&dq, q.size() * 2), "malloc dq");
  check(hipMalloc(&dk, k.size() * 2), "malloc dk");
  check(hipMemcpy(dq, q.data(), q.size() * 2, hipMemcpyHostToDevice), "copy dq");
  check(hipMemcpy(dk, k.data(), k.size() * 2, hipMemcpyHostToDevice), "copy dk");
  std::vector<int32_t> order(std::size_t(H) * V);
  for (int h = 0; h < H; ++h)
    for (int r = 0; r < V; ++r) order[std::size_t(h) * V + r] = r;
  auto samples = hilbert_samples({1, 1, V});
  int32_t *dsamples, *dorder, *dperm;
  check(hipMalloc(&dsamples, samples.size() * 4), "malloc samples");
  check(hipMalloc(&dorder, order.size() * 4), "malloc dorder");
  check(hipMalloc(&dperm, std::size_t(H) * V * 4), "malloc dperm");
  check(hipMemcpy(dsamples, samples.data(), samples.size() * 4, hipMemcpyHostToDevice), "copy samples");
  check(hipMemcpy(dorder, order.data(), order.size() * 4, hipMemcpyHostToDevice), "copy dorder");
  Source src{};
  src.q = dq; src.k = dk; src.v = dk;
  src.row_stride = width; src.kv_row_stride = width; src.head_stride = D;
  src.input = Input::normed; src.queries = V;
  Domain domain{.rows = dorder, .samples = dsamples, .video_tokens = V, .heads = H};
  void* ws;
  check(hipMalloc(&ws, reblock_bytes(V, H)), "malloc reblock ws");
  reblock(src, domain, nullptr, ws, dperm, dperm, stream);
  check(hipDeviceSynchronize(), "reblock large sync");
  auto perm = d2h(dperm, std::size_t(H) * V);
  bool ok = true;
  for (int h = 0; h < H && ok; ++h) {
    std::vector<unsigned char> seen(V, 0);
    for (int t = 0; t < V; ++t) {
      const int e = perm[std::size_t(h) * V + t];
      if (e < 0 || e >= V || seen[e]) {
        std::fprintf(stderr, "reblock large invalid h=%d t=%d e=%d\n", h, t, e);
        ok = false; break;
      }
      seen[e] = 1;
    }
  }
  std::printf("reblock large V=%d H=%d bijective=%d\n", V, H, int(ok));
  if (!ok) { std::fprintf(stderr, "reblock large FAILED\n"); std::exit(1); }
  hipFree(dq); hipFree(dk); hipFree(dsamples); hipFree(dorder); hipFree(dperm); hipFree(ws);
}

static void test_route_large(hipStream_t stream, std::mt19937& rng) {
  constexpr int ROWS = 9601, VIDEO = 8580, HEADS = 2, D = 128;
  constexpr float TOPK = 0.2f;
  const int width = HEADS * D;
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  std::vector<__hip_bfloat16> q(std::size_t(ROWS) * width), k(std::size_t(ROWS) * width), v(std::size_t(ROWS) * width);
  for (auto& x : q) x = __hip_bfloat16(dist(rng));
  for (auto& x : k) x = __hip_bfloat16(dist(rng));
  for (auto& x : v) x = __hip_bfloat16(dist(rng));
  __hip_bfloat16 *dq, *dk, *dv;
  check(hipMalloc(&dq, q.size() * 2), "malloc dq");
  check(hipMalloc(&dk, k.size() * 2), "malloc dk");
  check(hipMalloc(&dv, v.size() * 2), "malloc dv");
  check(hipMemcpy(dq, q.data(), q.size() * 2, hipMemcpyHostToDevice), "copy dq");
  check(hipMemcpy(dk, k.data(), k.size() * 2, hipMemcpyHostToDevice), "copy dk");
  check(hipMemcpy(dv, v.data(), v.size() * 2, hipMemcpyHostToDevice), "copy dv");
  std::vector<int32_t> order(std::size_t(HEADS) * ROWS);
  for (int h = 0; h < HEADS; ++h)
    for (int r = 0; r < ROWS; ++r) order[std::size_t(h) * ROWS + r] = r;
  std::vector<int32_t> perm(std::size_t(HEADS) * VIDEO);
  for (int h = 0; h < HEADS; ++h)
    for (int t = 0; t < VIDEO; ++t) perm[std::size_t(h) * VIDEO + t] = t;
  int32_t *dorder, *dperm;
  check(hipMalloc(&dorder, order.size() * 4), "malloc dorder");
  check(hipMalloc(&dperm, perm.size() * 4), "malloc dperm");
  check(hipMemcpy(dorder, order.data(), order.size() * 4, hipMemcpyHostToDevice), "copy dorder");
  check(hipMemcpy(dperm, perm.data(), perm.size() * 4, hipMemcpyHostToDevice), "copy dperm");
  Source src{};
  src.q = dq; src.k = dk; src.v = dv;
  src.row_stride = width; src.kv_row_stride = width; src.head_stride = D;
  src.input = Input::normed; src.queries = ROWS;
  const spark::Dims dims = spark::make_dims(ROWS, ROWS, HEADS, VIDEO, TOPK);
  void* ws;
  check(hipMalloc(&ws, spark_bytes(ROWS, HEADS)), "malloc ws");
  const spark::Buffers b = spark::carve(ws, dims);
  spark::quantize(src, dims, dperm, dperm, dorder, b, stream);
  spark::quantize_and_summarize_kv(src, dims, dperm, dorder, b, stream, false, false);
  spark::route(dims, b, stream);
  check(hipDeviceSynchronize(), "route large sync");
  auto centroid = d2h(b.centroid, std::size_t(HEADS) * dims.tiles * D);
  auto centroid_scale = d2h(b.centroid_scale, std::size_t(HEADS) * dims.tiles);
  auto pool_k = d2h(b.pool_k, std::size_t(HEADS) * dims.padded * D);
  auto pool_scale = d2h(b.pool_scale, std::size_t(HEADS) * dims.padded);
  auto keys = d2h(b.keys, std::size_t(HEADS) * dims.tiles * dims.tiles);
  auto key_count = d2h(b.key_count, std::size_t(HEADS) * dims.tiles);
  auto unrouted = d2h(b.unrouted, std::size_t(HEADS) * dims.tiles * dims.words);
  int mismatches = 0, bad_values = 0;
  const int words = dims.words;
  for (int h = 0; h < HEADS; ++h) {
    for (int qb = 0; qb < dims.tiles; ++qb) {
      const std::size_t qs = std::size_t(h) * dims.tiles + qb;
      if (qb >= dims.sink_first) {
        if (key_count[qs] != dims.tiles) ++mismatches;
        for (int k = 0; k < dims.tiles; ++k)
          if (keys[qs * dims.tiles + k] != uint16_t(k)) ++mismatches;
        for (int w = 0; w < words; ++w)
          if (unrouted[qs * words + w] != 0u) ++mismatches;
        continue;
      }
      struct Scored { uint16_t code; int kb; };
      std::vector<Scored> scored;
      for (int k = 0; k < dims.sink_first; ++k) {
        int acc = 0;
        const int8_t* cr = &centroid[(std::size_t(h) * dims.tiles + qb) * D];
        const int8_t* pr = &pool_k[(std::size_t(h) * dims.padded + k) * D];
        for (int d = 0; d < D; ++d) acc += int(cr[d]) * int(pr[d]);
        const float score = float(acc) * centroid_scale[std::size_t(h) * dims.tiles + qb] *
                            0.08838834764831845f * 1.4426950408889634f *
                            pool_scale[std::size_t(h) * dims.padded + k];
        scored.push_back({ordered_half(score), k});
      }
      std::sort(scored.begin(), scored.end(), [](const Scored& a, const Scored& b) {
        if (a.code != b.code) return a.code > b.code;
        return a.kb < b.kb;
      });
      std::vector<unsigned char> selected(dims.tiles, 0);
      for (int i = 0; i < dims.topk && i < int(scored.size()); ++i) selected[scored[i].kb] = 1;
      for (int k = dims.sink_first; k < dims.tiles; ++k) selected[k] = 1;
      std::vector<uint16_t> expected_keys;
      for (int k = 0; k < dims.tiles; ++k)
        if (selected[k]) expected_keys.push_back(uint16_t(k));
      if (key_count[qs] != int(expected_keys.size())) ++mismatches;
      for (int i = 0; i < int(expected_keys.size()); ++i)
        if (keys[qs * dims.tiles + i] != expected_keys[i]) ++mismatches;
      for (int w = 0; w < words; ++w) {
        uint32_t un = 0u;
        for (int bidx = 0; bidx < 32; ++bidx) {
          const int k = w * 32 + bidx;
          if (k < dims.tiles && !selected[k]) un |= (1u << bidx);
        }
        if (unrouted[qs * words + w] != un) ++mismatches;
      }
      if (key_count[qs] < 0 || key_count[qs] > dims.tiles) ++bad_values;
      for (int i = 0; i < key_count[qs]; ++i)
        if (keys[qs * dims.tiles + i] >= dims.tiles) ++bad_values;
    }
  }
  std::printf("route large rows=%d video=%d tiles=%d sink_first=%d topk=%d words=%d groups=%d: mismatches=%d bad=%d\n",
              ROWS, VIDEO, dims.tiles, dims.sink_first, dims.topk, dims.words, dims.padded / 64, mismatches, bad_values);
  if (mismatches || bad_values) { std::fprintf(stderr, "route large FAILED\n"); std::exit(1); }
  hipFree(dq); hipFree(dk); hipFree(dv); hipFree(dorder); hipFree(dperm); hipFree(ws);
}

static void test_spark(hipStream_t stream, std::mt19937& rng) {
  constexpr int ROWS = 1200, VIDEO = 1088, HEADS = 2, D = 128;
  constexpr float TOPK = 0.35f;
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  std::uniform_real_distribution<float> cdist(-1.f, 1.f);
  const int width = HEADS * D;
  std::vector<__hip_bfloat16> qkv(std::size_t(ROWS) * 3 * width);
  for (auto& x : qkv) x = __hip_bfloat16(dist(rng));
  std::vector<__hip_bfloat16> qn(D), kn(D), rope(std::size_t(ROWS) * 192);
  for (auto& x : qn) x = __hip_bfloat16(4.f * (0.5f + 0.5f * std::fabs(dist(rng))));
  for (auto& x : kn) x = __hip_bfloat16(4.f * (0.5f + 0.5f * std::fabs(dist(rng))));
  for (auto& x : rope) x = __hip_bfloat16(cdist(rng));

  __hip_bfloat16 *dqkv, *dqn, *dkn, *drope, *dout, *dout_full;
  check(hipMalloc(&dqkv, qkv.size() * 2), "malloc qkv");
  check(hipMalloc(&dqn, D * 2), "malloc qn");
  check(hipMalloc(&dkn, D * 2), "malloc kn");
  check(hipMalloc(&drope, rope.size() * 2), "malloc rope");
  check(hipMemcpy(dqkv, qkv.data(), qkv.size() * 2, hipMemcpyHostToDevice), "copy qkv");
  check(hipMemcpy(dqn, qn.data(), D * 2, hipMemcpyHostToDevice), "copy qn");
  check(hipMemcpy(dkn, kn.data(), D * 2, hipMemcpyHostToDevice), "copy kn");
  check(hipMemcpy(drope, rope.data(), rope.size() * 2, hipMemcpyHostToDevice), "copy rope");

  Args args{};
  args.qkv = dqkv; args.q_norm = dqn; args.k_norm = dkn; args.rope = drope;
  args.eps = 1e-6f; args.rows = ROWS; args.heads = HEADS;
  Source src = source(args, ROWS);

  std::vector<int32_t> order(std::size_t(HEADS) * ROWS);
  {
    std::vector<int32_t> vid(VIDEO), rest(ROWS - VIDEO);
    std::iota(vid.begin(), vid.end(), 0);
    std::iota(rest.begin(), rest.end(), VIDEO);
    std::shuffle(vid.begin(), vid.end(), rng);
    std::shuffle(rest.begin(), rest.end(), rng);
    for (int h = 0; h < HEADS; ++h) {
      for (int r = 0; r < VIDEO; ++r) order[std::size_t(h) * ROWS + r] = vid[r];
      for (int r = VIDEO; r < ROWS; ++r) order[std::size_t(h) * ROWS + r] = rest[r - VIDEO];
    }
  }
  std::vector<int32_t> samples = hilbert_samples({1, 1, VIDEO});
  int32_t *dsamples, *dperm, *dorder;
  check(hipMalloc(&dsamples, samples.size() * 4), "malloc samples");
  check(hipMemcpy(dsamples, samples.data(), samples.size() * 4, hipMemcpyHostToDevice), "copy samples");
  check(hipMalloc(&dperm, std::size_t(HEADS) * VIDEO * 4), "malloc perm");
  check(hipMalloc(&dorder, order.size() * 4), "malloc dorder");
  check(hipMemcpy(dorder, order.data(), order.size() * 4, hipMemcpyHostToDevice), "copy dorder");
  Domain domain{.rows = dorder, .samples = dsamples, .video_tokens = VIDEO, .heads = HEADS};
  const std::size_t reblock_need = reblock_bytes(VIDEO, HEADS);
  const std::size_t spark_need = spark_bytes(ROWS, HEADS);
  const std::size_t ws_bytes = std::max(reblock_need, spark_need);
  void* ws;
  check(hipMalloc(&ws, ws_bytes), "malloc workspace");
  reblock(src, domain, nullptr, ws, dperm, dperm, stream);
  check(hipDeviceSynchronize(), "reblock sync");
  auto perm_h = d2h(dperm, std::size_t(HEADS) * VIDEO);
  for (int h = 0; h < HEADS; ++h) {
    std::vector<unsigned char> seen(VIDEO, 0);
    for (int t = 0; t < VIDEO; ++t) {
      const int e = perm_h[std::size_t(h) * VIDEO + t];
      if (e < 0 || e >= VIDEO || seen[e]) {
        std::fprintf(stderr, "reblock permutation h=%d invalid at t=%d e=%d\n", h, t, e);
        std::exit(1);
      }
      seen[e] = 1;
    }
  }
  std::printf("reblock permutations: %d heads x %d video tokens bijective\n", HEADS, VIDEO);

  const spark::Dims dims = spark::make_dims(ROWS, ROWS, HEADS, VIDEO, TOPK);
  const spark::Buffers b = spark::carve(ws, dims);
  check(hipMemsetAsync(b.v_scale, 0, std::size_t(HEADS) * D * 4, stream), "memset v_scale");
  spark::quantize_qkv_fast(src, dims, dperm, dorder, b, stream);
  spark::quantize_and_summarize_kv(src, dims, dperm, dorder, b, stream, false, true);
  spark::route(dims, b, stream);
  check(hipMalloc(&dout, std::size_t(ROWS) * HEADS * D * 2), "malloc out");
  spark::run_exact(dims, dperm, dorder, b, dout, Path::mma_int8, stream);
  check(hipDeviceSynchronize(), "spark exact sync");

  HostSpark hs;
  hs.dims = dims; hs.heads = HEADS; hs.rows = ROWS; hs.video_tokens = VIDEO; hs.queries = ROWS; hs.out_heads = HEADS;
  hs.q = d2h(b.q, std::size_t(HEADS) * ROWS * D);
  hs.q_scale = d2h(b.q_scale, std::size_t(HEADS) * ROWS);
  hs.k = d2h(b.k, std::size_t(HEADS) * dims.tiles * 64 * D);
  hs.k_scale = d2h(b.k_scale, std::size_t(HEADS) * dims.tiles * 64);
  hs.v_t = d2h(b.v_t, std::size_t(HEADS) * dims.tiles * D * 64);
  hs.v_scale = d2h(b.v_scale, std::size_t(HEADS) * D);
  hs.summary_k = d2h(b.summary_k, std::size_t(HEADS) * dims.padded * D);
  hs.summary_scale = d2h(b.summary_scale, std::size_t(HEADS) * dims.padded);
  hs.summary_v = d2h(b.summary_v, std::size_t(HEADS) * (dims.padded / 64) * D * 64);
  hs.keys = d2h(b.keys, std::size_t(HEADS) * dims.tiles * dims.tiles);
  hs.key_count = d2h(b.key_count, std::size_t(HEADS) * dims.tiles);
  hs.unrouted = d2h(b.unrouted, std::size_t(HEADS) * dims.tiles * dims.words);
  hs.qperm = perm_h;
  hs.order = order;

  // --- Route oracle from device centroid/pool buffers ---
  auto centroid = d2h(b.centroid, std::size_t(HEADS) * dims.tiles * D);
  auto centroid_scale = d2h(b.centroid_scale, std::size_t(HEADS) * dims.tiles);
  auto pool_k = d2h(b.pool_k, std::size_t(HEADS) * dims.padded * D);
  auto pool_scale = d2h(b.pool_scale, std::size_t(HEADS) * dims.padded);
  int route_mismatch = 0;
  const int words = dims.words;
  for (int h = 0; h < HEADS; ++h) {
    for (int qb = 0; qb < dims.tiles; ++qb) {
      const std::size_t qs = std::size_t(h) * dims.tiles + qb;
      if (qb >= dims.sink_first) {
        if (hs.key_count[qs] != dims.tiles) ++route_mismatch;
        for (int k = 0; k < dims.tiles; ++k)
          if (hs.keys[qs * dims.tiles + k] != uint16_t(k)) ++route_mismatch;
        for (int w = 0; w < words; ++w)
          if (hs.unrouted[qs * words + w] != 0u) ++route_mismatch;
        continue;
      }
      struct Scored { uint16_t code; int kb; };
      std::vector<Scored> scored;
      scored.reserve(dims.sink_first);
      for (int k = 0; k < dims.sink_first; ++k) {
        int acc = 0;
        const int8_t* cr = &centroid[(std::size_t(h) * dims.tiles + qb) * D];
        const int8_t* pr = &pool_k[(std::size_t(h) * dims.padded + k) * D];
        for (int d = 0; d < D; ++d) acc += int(cr[d]) * int(pr[d]);
        const float score = float(acc) * centroid_scale[std::size_t(h) * dims.tiles + qb] *
                            0.08838834764831845f * 1.4426950408889634f *
                            pool_scale[std::size_t(h) * dims.padded + k];
        scored.push_back({ordered_half(score), k});
      }
      std::sort(scored.begin(), scored.end(), [](const Scored& a, const Scored& b) {
        if (a.code != b.code) return a.code > b.code;
        return a.kb < b.kb;
      });
      std::vector<unsigned char> selected(dims.tiles, 0);
      for (int i = 0; i < dims.topk && i < int(scored.size()); ++i) selected[scored[i].kb] = 1;
      for (int k = dims.sink_first; k < dims.tiles; ++k) selected[k] = 1;
      std::vector<uint16_t> expected_keys;
      for (int k = 0; k < dims.tiles; ++k)
        if (selected[k]) expected_keys.push_back(uint16_t(k));
      if (hs.key_count[qs] != int(expected_keys.size())) ++route_mismatch;
      for (int i = 0; i < int(expected_keys.size()); ++i)
        if (hs.keys[qs * dims.tiles + i] != expected_keys[i]) ++route_mismatch;
      for (int w = 0; w < words; ++w) {
        uint32_t un = 0u;
        for (int b = 0; b < 32; ++b) {
          const int k = w * 32 + b;
          if (k < dims.tiles && !selected[k]) un |= (1u << b);
        }
        if (hs.unrouted[qs * words + w] != un) ++route_mismatch;
      }
    }
  }
  std::printf("route oracle mismatches: %d\n", route_mismatch);
  if (route_mismatch) {
    std::fprintf(stderr, "route FAILED\n");
    std::exit(1);
  }

  // --- Quantize / summarize oracle (qkv path, using CPU norm+RoPE) ---
  std::vector<float> qhat(std::size_t(ROWS) * HEADS * D), khat(std::size_t(ROWS) * HEADS * D),
      vraw(std::size_t(ROWS) * HEADS * D);
  for (int r = 0; r < ROWS; ++r) {
    for (int h = 0; h < HEADS; ++h) {
      float qo[128], ko[128];
      const __hip_bfloat16* qrow = &qkv[std::size_t(r) * 3 * width + h * D];
      const __hip_bfloat16* krow = qrow + width;
      const __hip_bfloat16* vrow = krow + width;
      norm_rope_row_cpu(qrow, qn, rope, 1e-6f, r, qo);
      norm_rope_row_cpu(krow, kn, rope, 1e-6f, r, ko);
      for (int d = 0; d < D; ++d) {
        const std::size_t idx = (std::size_t(r) * HEADS + h) * D + d;
        qhat[idx] = bf16_round_host(qo[d]);
        khat[idx] = bf16_round_host(ko[d]);
        vraw[idx] = static_cast<float>(vrow[d]);
      }
    }
  }
  auto k_mean = d2h(b.k_mean, std::size_t(HEADS) * D);
  auto anchor = d2h(b.anchor, std::size_t(HEADS) * D);

  // expected v_scale and anchor
  double vscale_rel = 0.0, anchor_max_diff = 0.0;
  for (int h = 0; h < HEADS; ++h) {
    for (int d = 0; d < D; ++d) {
      float peak = 0.f;
      double asum = 0.0;
      for (int r = 0; r < ROWS; ++r) {
        peak = std::max(peak, std::fabs(vraw[(std::size_t(r) * HEADS + h) * D + d]));
        if (r < VIDEO) asum += qhat[(std::size_t(r) * HEADS + h) * D + d];
      }
      const float exp_vs = std::max(peak / 127.f, 1e-8f);
      const float got_vs = hs.v_scale[std::size_t(h) * D + d];
      vscale_rel = std::max(vscale_rel, double(std::abs(got_vs - exp_vs)) / std::max(1e-12, double(std::abs(exp_vs))));
      const float exp_anchor = float(asum / double(VIDEO));
      anchor_max_diff = std::max(anchor_max_diff, double(std::abs(anchor[std::size_t(h) * D + d] - exp_anchor)));
    }
  }
  // expected k_mean = mean over all tiles (unweighted by tile length) of tile K average
  double kmean_max_diff = 0.0;
  for (int h = 0; h < HEADS; ++h) {
    for (int d = 0; d < D; ++d) {
      double ksum = 0.0;
      for (int kb = 0; kb < dims.tiles; ++kb) {
        const int t0 = kb * 64, len = std::min(64, ROWS - t0);
        double tile_sum = 0.0;
        for (int s = 0; s < len; ++s) {
          const int t = t0 + s;
          const int e = map_row_host(t, perm_h.data(), order.data(), ROWS, VIDEO, h);
          tile_sum += khat[(std::size_t(e) * HEADS + h) * D + d];
        }
        ksum += tile_sum / double(len);
      }
      const float exp_km = float(ksum / double(dims.tiles));
      kmean_max_diff = std::max(kmean_max_diff, double(std::abs(k_mean[std::size_t(h) * D + d] - exp_km)));
    }
  }

  // q quantization check
  int q_code_max_diff = 0;
  double qscale_rel = 0.0;
  const int q_rows[] = {0, 1, 63, 64, 500, 1087, 1088, 1150, 1199};
  for (int h = 0; h < HEADS; ++h) {
    for (int t : q_rows) {
      const int e = map_row_host(t, perm_h.data(), order.data(), ROWS, VIDEO, h);
      float x[D];
      float amax = 0.f;
      for (int d = 0; d < D; ++d) {
        x[d] = qhat[(std::size_t(e) * HEADS + h) * D + d];
        amax = std::max(amax, std::fabs(x[d]));
      }
      const float scale = std::max(amax / 127.f, 1e-8f);
      const float gs = hs.q_scale[std::size_t(h) * ROWS + t];
      qscale_rel = std::max(qscale_rel, double(std::abs(gs - scale)) / std::max(1e-12, double(scale)));
      const int8_t* qrow = &hs.q[(std::size_t(h) * ROWS + t) * D];
      for (int d = 0; d < D; ++d) {
        const int got = int(qrow[permute_dim_host(d)]);
        const int exp = to_int8_host(x[d], 1.f / scale);
        q_code_max_diff = std::max(q_code_max_diff, std::abs(got - exp));
      }
    }
  }

  // k quantization + pool quantization + summary check on several tiles
  int k_code_max_diff = 0, pool_code_max_diff = 0, sumk_code_max_diff = 0, sumv_code_max_diff = 0;
  double kscale_rel = 0.0, poolscale_rel = 0.0, sumscale_rel = 0.0, sumslm_diff = 0.0;
  const int key_tiles[] = {0, 8, 17, 18};
  const int key_slots[] = {0, 1, 5, 47, 48, 63};
  const float kslog2 = 0.08838834764831845f * 1.4426950408889634f;
  for (int h = 0; h < HEADS; ++h) {
    for (int kb : key_tiles) {
      const int t0 = kb * 64, len = std::min(64, ROWS - t0);
      std::vector<float> avg_k(D, 0.f);
      std::vector<float> scores(len);
      std::vector<float> krows(std::size_t(len) * D), vrows(std::size_t(len) * D);
      for (int i = 0; i < len; ++i) {
        const int t = t0 + i;
        const int e = map_row_host(t, perm_h.data(), order.data(), ROWS, VIDEO, h);
        for (int d = 0; d < D; ++d) {
          const std::size_t idx = (std::size_t(e) * HEADS + h) * D + d;
          const float kv = khat[idx];
          krows[std::size_t(i) * D + d] = kv;
          vrows[std::size_t(i) * D + d] = vraw[idx];
          avg_k[d] += kv;
        }
      }
      for (int d = 0; d < D; ++d) avg_k[d] /= float(len);
      // pool_k / pool_scale
      {
        float amax = 0.f;
        for (int d = 0; d < D; ++d) amax = std::max(amax, std::fabs(avg_k[d] - k_mean[std::size_t(h) * D + d]));
        const float pscale = std::max(amax / 127.f, 1e-12f);
        const float got = pool_scale[std::size_t(h) * dims.padded + kb];
        poolscale_rel = std::max(poolscale_rel, double(std::abs(got - pscale)) / std::max(1e-12, double(pscale)));
        const int8_t* prow = &pool_k[(std::size_t(h) * dims.padded + kb) * D];
        for (int d = 0; d < D; ++d) {
          const int exp = to_int8_host(avg_k[d] - k_mean[std::size_t(h) * D + d], 1.f / pscale);
          pool_code_max_diff = std::max(pool_code_max_diff, std::abs(int(prow[permute_dim_host(d)]) - exp));
        }
      }
      // k quantized codes / scales
      for (int s : key_slots) {
        const int p = slot_of_host(s);
        const float2 gsc = hs.k_scale[(std::size_t(h) * dims.tiles + kb) * 64 + p];
        if (s >= len) {
          if (gsc.x != 0.f || gsc.y != -3.0e38f) {
            std::fprintf(stderr, "padded k_scale mismatch kb=%d s=%d\n", kb, s);
            std::exit(1);
          }
          continue;
        }
        float diff[D], amax = 0.f;
        for (int d = 0; d < D; ++d) {
          diff[d] = krows[std::size_t(s) * D + d] - k_mean[std::size_t(h) * D + d];
          amax = std::max(amax, std::fabs(diff[d]));
        }
        const float scale = std::max(amax / 127.f, 1e-8f);
        kscale_rel = std::max(kscale_rel, double(std::abs(gsc.x - scale)) / std::max(1e-12, double(scale)));
        const int8_t* krow = &hs.k[((std::size_t(h) * dims.tiles + kb) * 64 + p) * D];
        for (int d = 0; d < D; ++d) {
          const int exp = to_int8_host(diff[d], 1.f / scale);
          k_code_max_diff = std::max(k_code_max_diff, std::abs(int(krow[permute_dim_host(d)]) - exp));
        }
      }
      // summary computation
      float smax = -3.0e38f;
      for (int i = 0; i < len; ++i) {
        double dot = 0.0;
        for (int d = 0; d < D; ++d) dot += double(krows[std::size_t(i) * D + d]) * double(anchor[std::size_t(h) * D + d]);
        scores[i] = float(dot) * kslog2;
        smax = std::max(smax, scores[i]);
      }
      float sden = 0.f;
      for (int i = 0; i < len; ++i) {
        scores[i] = std::exp2(scores[i] - smax);
        sden += scores[i];
      }
      float sk_float[D], sk_bf[D];
      for (int d = 0; d < D; ++d) {
        double acc = 0.0;
        for (int i = 0; i < len; ++i) acc += double(scores[i]) * double(krows[std::size_t(i) * D + d]);
        sk_float[d] = float(acc / double(sden));
        sk_bf[d] = bf16_round_host(sk_float[d]);
      }
      double adot = 0.0;
      for (int d = 0; d < D; ++d) adot += double(anchor[std::size_t(h) * D + d]) * double(sk_float[d]);
      const float slm = smax + std::log2(sden) - float(adot) * kslog2;
      {
        float diff[D], amax = 0.f;
        for (int d = 0; d < D; ++d) {
          diff[d] = sk_bf[d] - k_mean[std::size_t(h) * D + d];
          amax = std::max(amax, std::fabs(diff[d]));
        }
        const float scale = std::max(amax / 127.f, 1e-8f);
        const int phys = (kb / 64) * 64 + slot_of_host(kb % 64);
        const float2 got_sc = hs.summary_scale[std::size_t(h) * dims.padded + phys];
        sumscale_rel = std::max(sumscale_rel, double(std::abs(got_sc.x - scale)) / std::max(1e-12, double(scale)));
        sumslm_diff = std::max(sumslm_diff, double(std::abs(got_sc.y - slm)));
        const int8_t* skrow = &hs.summary_k[(std::size_t(h) * dims.padded + phys) * D];
        const int got_phys = phys;
        (void)got_phys;
        for (int d = 0; d < D; ++d) {
          const int exp = to_int8_host(diff[d], 1.f / scale);
          sumk_code_max_diff = std::max(sumk_code_max_diff, std::abs(int(skrow[permute_dim_host(d)]) - exp));
        }
        // summary_v
        for (int ch = 0; ch < D; ++ch) {
          double acc = 0.0;
          for (int i = 0; i < len; ++i) acc += double(scores[i]) * double(vrows[std::size_t(i) * D + ch]);
          const float sv_bf = bf16_round_host(float(acc / double(sden)));
          const int exp = to_int8_host(sv_bf, 1.f / hs.v_scale[std::size_t(h) * D + ch]);
          const int got = int(hs.summary_v[((std::size_t(h) * (dims.padded / 64) + kb / 64) * D + ch) * 64 + (kb % 64)]);
          sumv_code_max_diff = std::max(sumv_code_max_diff, std::abs(got - exp));
        }
      }
    }
  }
  std::printf("quantize/summarize: vscale_rel=%.3g anchor_diff=%.3g kmean_diff=%.3g qscale_rel=%.3g qcode_max=%d\n",
              vscale_rel, anchor_max_diff, kmean_max_diff, qscale_rel, q_code_max_diff);
  std::printf("quantize/summarize: kscale_rel=%.3g kcode_max=%d poolscale_rel=%.3g poolcode_max=%d sumscale_rel=%.3g slm_diff=%.3g sumk_max=%d sumv_max=%d\n",
              kscale_rel, k_code_max_diff, poolscale_rel, pool_code_max_diff, sumscale_rel, sumslm_diff,
              sumk_code_max_diff, sumv_code_max_diff);
  if (vscale_rel > 1e-4 || anchor_max_diff > 1e-4 || kmean_max_diff > 2e-4 || qscale_rel > 1e-4 ||
      q_code_max_diff > 1 || kscale_rel > 1e-4 || k_code_max_diff > 1 || poolscale_rel > 1e-3 ||
      pool_code_max_diff > 2 || sumscale_rel > 2e-3 || sumslm_diff > 2e-2 || sumk_code_max_diff > 2 ||
      sumv_code_max_diff > 2) {
    std::fprintf(stderr, "quantize/summarize FAILED\n");
    std::exit(1);
  }

  // --- Exact oracle ---
  auto out_h = d2h(dout, std::size_t(ROWS) * HEADS * D);
  double max_abs = 0.0, max_rel = 0.0;
  for (int h = 0; h < HEADS; ++h) {
    std::vector<float> ref = exact_oracle_head(hs, h);
    for (int e = 0; e < ROWS; ++e) {
      for (int d = 0; d < D; ++d) {
        const std::size_t idx = (std::size_t(e) * HEADS + h) * D + d;
        const float got = static_cast<float>(out_h[idx]);
        const float r = ref[idx];
        const double a = std::abs(double(got) - double(r));
        max_abs = std::max(max_abs, a);
        max_rel = std::max(max_rel, a / std::max(1e-1, double(std::abs(r))));
      }
    }
  }
  std::printf("spark exact vs CPU oracle (rows=%d video=%d heads=%d tiles=%d topk=%d): max_abs=%.6g max_rel=%.6g\n",
              ROWS, VIDEO, HEADS, dims.tiles, dims.topk, max_abs, max_rel);
  if (max_abs > 5e-3 || max_rel > 2e-2 || !std::isfinite(max_abs)) {
    std::fprintf(stderr, "spark exact FAILED\n");
    std::exit(1);
  }

  // --- Full run_spark_ordered wiring on a fresh workspace ---
  void* ws2;
  check(hipMalloc(&ws2, ws_bytes), "malloc ws2");
  check(hipMalloc(&dout_full, std::size_t(ROWS) * HEADS * D * 2), "malloc out_full");
  SparkArgs sa{};
  sa.rows = ROWS; sa.heads = HEADS; sa.video_tokens = VIDEO; sa.topk = TOPK;
  sa.query_permutation = dperm; sa.key_permutation = dperm;
  spark::run_spark_ordered(src, sa, dorder, ws2, dout_full, Path::mma_int8, stream);
  check(hipDeviceSynchronize(), "spark full sync");
  auto out_full_h = d2h(dout_full, std::size_t(ROWS) * HEADS * D);
  double full_diff = 0.0;
  for (std::size_t i = 0; i < out_h.size(); ++i)
    full_diff = std::max(full_diff, double(std::abs(float(out_h[i]) - float(out_full_h[i]))));
  std::printf("spark full dispatch vs manual pipeline: max_abs=%.6g\n", full_diff);
  if (full_diff > 1e-6) {
    std::fprintf(stderr, "spark full dispatch FAILED\n");
    std::exit(1);
  }

  hipFree(ws); hipFree(ws2); hipFree(dperm); hipFree(dsamples); hipFree(dorder);
  hipFree(dout); hipFree(dout_full);
  hipFree(dqkv); hipFree(dqn); hipFree(dkn); hipFree(drope);
}

int main() {
  std::mt19937 rng(4242);
  hipStream_t stream;
  check(hipStreamCreate(&stream), "stream create");
  test_factor_project(stream, rng);
  test_reblock_clusters(stream, rng);
  test_reblock_large(stream, rng);
  test_route_large(stream, rng);
  test_spark(stream, rng);
  check(hipStreamDestroy(stream), "stream destroy");
  std::printf("SPARK SMOKE OK\n");
  return 0;
}
