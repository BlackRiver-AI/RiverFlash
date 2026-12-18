// Numerical checks for the RiverFlash HIP SolH3DWDHead kernels against CPU
// references implementing the upstream semantics (projection, expand/permute,
// block RoPE, QK RMSNorm+RoPE split, indexed window attention, RGB unpatchify).
#include "models/h3/kernels/dwd_kernels.h"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace tela::model::dwd;

static void check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP error in %s: %s\n", what, hipGetErrorString(e));
    std::exit(2);
  }
}

static float bf(const __hip_bfloat16& v) { return __bfloat162float(v); }

static void test_project_norm_params() {
  constexpr int N = 2 * k_dit_hidden;
  std::mt19937 rng(1);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  std::vector<float> t(k_t_dim), w(std::size_t(N) * k_t_dim), b(N), ref(N);
  for (float& v : t) v = dist(rng) * 3.f;
  for (float& v : w) v = dist(rng) * 0.1f;
  for (float& v : b) v = dist(rng) * 0.5f;
  for (int c = 0; c < N; ++c) {
    double acc = double(b[c]);
    for (int k = 0; k < k_t_dim; ++k) {
      const float tk = t[k];
      acc = std::fma(double(tk / (1.f + std::exp(-tk))), double(w[std::size_t(c) * k_t_dim + k]), acc);
    }
    ref[c] = float(acc);
  }
  float *dt = nullptr, *dw = nullptr, *db = nullptr, *dout = nullptr;
  check(hipMalloc(&dt, t.size() * sizeof(float)), "malloc t");
  check(hipMalloc(&dw, w.size() * sizeof(float)), "malloc w");
  check(hipMalloc(&db, b.size() * sizeof(float)), "malloc b");
  check(hipMalloc(&dout, ref.size() * sizeof(float)), "malloc out");
  check(hipMemcpy(dt, t.data(), t.size() * 4, hipMemcpyHostToDevice), "copy t");
  check(hipMemcpy(dw, w.data(), w.size() * 4, hipMemcpyHostToDevice), "copy w");
  check(hipMemcpy(db, b.data(), b.size() * 4, hipMemcpyHostToDevice), "copy b");
  project_norm_params(dt, dw, db, dout, nullptr);
  check(hipDeviceSynchronize(), "project_norm_params");
  std::vector<float> got(N);
  check(hipMemcpy(got.data(), dout, got.size() * 4, hipMemcpyDeviceToHost), "copy out");
  double max_abs = 0.0;
  for (int i = 0; i < N; ++i) max_abs = std::max(max_abs, double(std::fabs(got[i] - ref[i])));
  std::printf("dwd project_norm_params cols=%d: max_abs=%.6g\n", N, max_abs);
  if (max_abs > 2e-5) { std::fprintf(stderr, "project_norm_params FAILED\n"); std::exit(1); }
  hipFree(dt); hipFree(dw); hipFree(db); hipFree(dout);
}

static void test_expand_permute() {
  constexpr int n_b = 2, ph = 3, pw = 2;
  const int h = ph * 2, w = pw * 2;
  const std::size_t src_n = std::size_t(n_b) * ph * pw * k_expand_dim;
  const std::size_t dst_n = std::size_t(n_b) * h * w * k_dim;
  std::mt19937 rng(2);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  std::vector<__hip_bfloat16> src(src_n), dst(dst_n), ref(dst_n);
  for (auto& v : src) v = __hip_bfloat16(dist(rng));
  for (int t = 0; t < n_b; ++t)
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x)
        for (int d = 0; d < k_dim; ++d) {
          const std::size_t src_row = (std::size_t(t) * ph + (y >> 1)) * pw + (x >> 1);
          const int src_col = ((y & 1) * 2 + (x & 1)) * k_dim + d;
          ref[(std::size_t(t) * h * w + std::size_t(y) * w + x) * k_dim + d] = src[src_row * k_expand_dim + src_col];
        }
  __hip_bfloat16 *dsrc = nullptr, *ddst = nullptr;
  check(hipMalloc(&dsrc, src_n * 2), "malloc src");
  check(hipMalloc(&ddst, dst_n * 2), "malloc dst");
  check(hipMemcpy(dsrc, src.data(), src_n * 2, hipMemcpyHostToDevice), "copy src");
  expand_permute(dsrc, n_b, ph, pw, ddst, nullptr);
  check(hipDeviceSynchronize(), "expand_permute");
  check(hipMemcpy(dst.data(), ddst, dst_n * 2, hipMemcpyDeviceToHost), "copy dst");
  int mismatches = 0;
  for (std::size_t i = 0; i < dst_n; ++i)
    if (std::memcmp(&dst[i], &ref[i], 2) != 0) ++mismatches;
  std::printf("dwd expand_permute n_b=%d ph=%d pw=%d: mismatches=%d\n", n_b, ph, pw, mismatches);
  if (mismatches != 0) { std::fprintf(stderr, "expand_permute FAILED\n"); std::exit(1); }
  hipFree(dsrc); hipFree(ddst);
}

static void test_build_block_rope() {
  constexpr int t0 = 5, n_b = 3, h = 4, w = 5, shift_s = 8, shift_t = 2;
  const int tok = n_b * h * w;
  const int total = (tok + k_global) * k_rope_pairs;
  std::vector<float2> ref(total);
  const float inv_freq[8] = {1.f, 0.5623413251903491f, 0.31622776601683794f, 0.17782794100389228f,
                             0.1f, 0.05623413251903491f, 0.03162277660168379f, 0.01778279410038923f};
  for (int row = 0; row < tok + k_global; ++row)
    for (int pair = 0; pair < k_rope_pairs; ++pair) {
      if (row >= tok) { ref[row * k_rope_pairs + pair] = make_float2(1.f, 0.f); continue; }
      const int x = row % w, rem = row / w, y = rem % h, t = t0 + rem / h;
      const int axis = pair / 8, fi = pair % 8;
      float coord = 0.f;
      if (axis == 0) coord = (float((t + shift_t) % k_block_t) + 0.5f) / float(k_block_t) * 2.f - 1.f;
      else if (axis == 1) coord = (float((y + shift_s) % k_window) + 0.5f) / float(k_window) * 2.f - 1.f;
      else coord = (float((x + shift_s) % k_window) + 0.5f) / float(k_window) * 2.f - 1.f;
      const float angle = 2.f * float(M_PI) * coord * inv_freq[fi];
      float s = 0.f, c = 1.f;
      sincosf(angle, &s, &c);
      ref[row * k_rope_pairs + pair] = make_float2(c, s);
    }
  float2* drope = nullptr;
  check(hipMalloc(&drope, total * sizeof(float2)), "malloc rope");
  build_block_rope(t0, n_b, h, w, shift_s, shift_t, drope, nullptr);
  check(hipDeviceSynchronize(), "build_block_rope");
  std::vector<float2> got(total);
  check(hipMemcpy(got.data(), drope, total * sizeof(float2), hipMemcpyDeviceToHost), "copy rope");
  double max_abs = 0.0;
  for (int i = 0; i < total; ++i) {
    max_abs = std::max(max_abs, double(std::fabs(got[i].x - ref[i].x)));
    max_abs = std::max(max_abs, double(std::fabs(got[i].y - ref[i].y)));
  }
  std::printf("dwd build_block_rope entries=%d: max_abs=%.6g\n", total, max_abs);
  if (max_abs > 2e-5) { std::fprintf(stderr, "build_block_rope FAILED\n"); std::exit(1); }
  hipFree(drope);
}

static void test_split_rms_rope_qkv() {
  constexpr int rows = 7;
  std::mt19937 rng(3);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  std::vector<__hip_bfloat16> qkv(std::size_t(rows) * k_qkv_dim);
  for (auto& v : qkv) v = __hip_bfloat16(dist(rng));
  std::vector<float2> rope(std::size_t(rows) * k_rope_pairs);
  for (auto& v : rope) {
    const float a = dist(rng) * float(M_PI);
    float s = 0.f, c = 1.f;
    sincosf(a, &s, &c);
    v = make_float2(c, s);
  }
  const std::size_t out_n = std::size_t(rows) * k_heads * k_head_dim;
  std::vector<__hip_bfloat16> qref(out_n), kref(out_n), vref(out_n);
  for (int r = 0; r < rows; ++r) {
    for (int h = 0; h < k_heads; ++h) {
      const __hip_bfloat16* base = qkv.data() + std::size_t(r) * k_qkv_dim + std::size_t(h) * (3 * k_head_dim);
      const std::size_t off = std::size_t(r * k_heads + h) * k_head_dim;
      for (int d = 0; d < k_head_dim; ++d) vref[off + d] = base[2 * k_head_dim + d];
      const float2* rp = rope.data() + std::size_t(r) * k_rope_pairs;
      for (int which = 0; which < 2; ++which) {
        const __hip_bfloat16* src = base + which * k_head_dim;
        std::vector<__hip_bfloat16>& dst = (which == 0 ? qref : kref);
        float ss = 0.f;
        for (int d = 0; d < k_head_dim; ++d) { const float a = bf(src[d]); ss += a * a; }
        const float inv = 1.f / std::sqrt(ss / float(k_head_dim) + k_dec_eps);
        float s[k_head_dim];
        for (int d = 0; d < k_head_dim; ++d) s[d] = bf(src[d]) * inv;
        float out[k_head_dim];
        for (int d = 0; d < k_head_dim; ++d) out[d] = s[d];
        for (int p = 0; p < k_rope_pairs; ++p) {
          const float2 cs = rp[p];
          out[p] = s[p] * cs.x - s[p + k_rope_pairs] * cs.y;
          out[p + k_rope_pairs] = s[p] * cs.y + s[p + k_rope_pairs] * cs.x;
        }
        for (int d = 0; d < k_head_dim; ++d) dst[off + d] = __hip_bfloat16(out[d]);
      }
    }
  }
  __hip_bfloat16 *dqkv = nullptr, *dq = nullptr, *dk = nullptr, *dv = nullptr;
  float2* drope = nullptr;
  check(hipMalloc(&dqkv, qkv.size() * 2), "malloc qkv");
  check(hipMalloc(&drope, rope.size() * sizeof(float2)), "malloc rope");
  check(hipMalloc(&dq, out_n * 2), "malloc q");
  check(hipMalloc(&dk, out_n * 2), "malloc k");
  check(hipMalloc(&dv, out_n * 2), "malloc v");
  check(hipMemcpy(dqkv, qkv.data(), qkv.size() * 2, hipMemcpyHostToDevice), "copy qkv");
  check(hipMemcpy(drope, rope.data(), rope.size() * sizeof(float2), hipMemcpyHostToDevice), "copy rope");
  split_rms_rope_qkv(dqkv, drope, rows, dq, dk, dv, nullptr);
  check(hipDeviceSynchronize(), "split_rms_rope_qkv");
  std::vector<__hip_bfloat16> qgot(out_n), kgot(out_n), vgot(out_n);
  check(hipMemcpy(qgot.data(), dq, out_n * 2, hipMemcpyDeviceToHost), "copy q");
  check(hipMemcpy(kgot.data(), dk, out_n * 2, hipMemcpyDeviceToHost), "copy k");
  check(hipMemcpy(vgot.data(), dv, out_n * 2, hipMemcpyDeviceToHost), "copy v");
  double max_abs = 0.0;
  int vmismatch = 0;
  for (std::size_t i = 0; i < out_n; ++i) {
    max_abs = std::max(max_abs, double(std::fabs(bf(qgot[i]) - bf(qref[i]))));
    max_abs = std::max(max_abs, double(std::fabs(bf(kgot[i]) - bf(kref[i]))));
    if (std::memcmp(&vgot[i], &vref[i], 2) != 0) ++vmismatch;
  }
  std::printf("dwd split_rms_rope_qkv rows=%d: max_abs=%.6g v_mismatches=%d\n", rows, max_abs, vmismatch);
  if (max_abs > 3e-2 || vmismatch != 0) { std::fprintf(stderr, "split_rms_rope_qkv FAILED\n"); std::exit(1); }
  hipFree(dqkv); hipFree(drope); hipFree(dq); hipFree(dk); hipFree(dv);
}

static void test_indexed_attend() {
  constexpr int ring_rows = 512;
  constexpr int heads = k_heads, dim = k_head_dim;
  constexpr int q0 = 70, k0 = 45;   // multi-query tile + tail key tile
  constexpr int q1 = 5, k1 = 70;    // global-style short query + multi key tile
  std::mt19937 rng(4);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  const std::size_t row_elems = std::size_t(heads) * dim;
  std::vector<__hip_bfloat16> qring(ring_rows * row_elems), kring(ring_rows * row_elems),
      vring(ring_rows * row_elems), oref(ring_rows * row_elems, __hip_bfloat16(0.f));
  for (auto& v : qring) v = __hip_bfloat16(dist(rng));
  for (auto& v : kring) v = __hip_bfloat16(dist(rng));
  for (auto& v : vring) v = __hip_bfloat16(dist(rng));
  std::vector<int> q_idx, k_idx;
  std::vector<WindowDesc> descs;
  std::vector<int> tile_win, tile_q0;
  for (int i = 0; i < q0; ++i) q_idx.push_back((i * 3 + 5) % ring_rows);
  for (int i = 0; i < k0; ++i) k_idx.push_back((i * 5 + 1) % ring_rows);
  descs.push_back({0, q0, 0, k0});
  for (int t = 0; t < q0; t += 64) { tile_win.push_back(0); tile_q0.push_back(t); }
  const int qoff1 = int(q_idx.size()), koff1 = int(k_idx.size());
  for (int i = 0; i < q1; ++i) q_idx.push_back(200 + i);
  for (int i = 0; i < k1; ++i) k_idx.push_back((i * 7 + 11) % ring_rows);
  descs.push_back({qoff1, q1, koff1, k1});
  tile_win.push_back(1); tile_q0.push_back(0);
  const int total_tiles = int(tile_win.size());

  const double scale = 0.125;  // 1/sqrt(64)
  for (int tile = 0; tile < total_tiles; ++tile) {
    const WindowDesc& d = descs[tile_win[tile]];
    const int qb = tile_q0[tile];
    for (int h = 0; h < heads; ++h) {
      for (int ql = qb; ql < std::min(qb + 64, d.q_len); ++ql) {
        const int qslot = q_idx[d.q_off + ql];
        std::vector<double> scores(d.k_len);
        double mx = -1e300;
        for (int kl = 0; kl < d.k_len; ++kl) {
          const int kslot = k_idx[d.k_off + kl];
          double dot = 0.0;
          for (int c = 0; c < dim; ++c)
            dot += double(bf(qring[qslot * row_elems + h * dim + c])) *
                   double(bf(kring[kslot * row_elems + h * dim + c]));
          scores[kl] = dot * scale;
          mx = std::max(mx, scores[kl]);
        }
        double sum = 0.0;
        for (int kl = 0; kl < d.k_len; ++kl) { scores[kl] = std::exp(scores[kl] - mx); sum += scores[kl]; }
        for (int c = 0; c < dim; ++c) {
          double acc = 0.0;
          for (int kl = 0; kl < d.k_len; ++kl) {
            const int kslot = k_idx[d.k_off + kl];
            acc += scores[kl] * double(bf(vring[kslot * row_elems + h * dim + c]));
          }
          oref[qslot * row_elems + h * dim + c] = __hip_bfloat16(float(acc / sum));
        }
      }
    }
  }

  __hip_bfloat16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
  int *dqi = nullptr, *dki = nullptr, *dtw = nullptr, *dtq = nullptr;
  WindowDesc* dd = nullptr;
  check(hipMalloc(&dq, qring.size() * 2), "malloc qring");
  check(hipMalloc(&dk, kring.size() * 2), "malloc kring");
  check(hipMalloc(&dv, vring.size() * 2), "malloc vring");
  check(hipMalloc(&dout, oref.size() * 2), "malloc out");
  check(hipMalloc(&dqi, q_idx.size() * 4), "malloc qidx");
  check(hipMalloc(&dki, k_idx.size() * 4), "malloc kidx");
  check(hipMalloc(&dd, descs.size() * sizeof(WindowDesc)), "malloc desc");
  check(hipMalloc(&dtw, tile_win.size() * 4), "malloc tw");
  check(hipMalloc(&dtq, tile_q0.size() * 4), "malloc tq");
  check(hipMemset(dout, 0, oref.size() * 2), "zero out");
  check(hipMemcpy(dq, qring.data(), qring.size() * 2, hipMemcpyHostToDevice), "copy qring");
  check(hipMemcpy(dk, kring.data(), kring.size() * 2, hipMemcpyHostToDevice), "copy kring");
  check(hipMemcpy(dv, vring.data(), vring.size() * 2, hipMemcpyHostToDevice), "copy vring");
  check(hipMemcpy(dqi, q_idx.data(), q_idx.size() * 4, hipMemcpyHostToDevice), "copy qidx");
  check(hipMemcpy(dki, k_idx.data(), k_idx.size() * 4, hipMemcpyHostToDevice), "copy kidx");
  check(hipMemcpy(dd, descs.data(), descs.size() * sizeof(WindowDesc), hipMemcpyHostToDevice), "copy desc");
  check(hipMemcpy(dtw, tile_win.data(), tile_win.size() * 4, hipMemcpyHostToDevice), "copy tw");
  check(hipMemcpy(dtq, tile_q0.data(), tile_q0.size() * 4, hipMemcpyHostToDevice), "copy tq");
  indexed_attend(dq, dk, dv, dqi, dki, dd, dtw, dtq, total_tiles, dout, nullptr);
  check(hipDeviceSynchronize(), "indexed_attend");
  std::vector<__hip_bfloat16> ogot(oref.size());
  check(hipMemcpy(ogot.data(), dout, oref.size() * 2, hipMemcpyDeviceToHost), "copy out");

  std::vector<char> written(ring_rows, 0);
  for (int i = 0; i < q0; ++i) written[q_idx[i]] = 1;
  for (int i = 0; i < q1; ++i) written[q_idx[qoff1 + i]] = 1;
  double max_abs = 0.0;
  int stray = 0;
  for (int r = 0; r < ring_rows; ++r) {
    for (std::size_t c = 0; c < row_elems; ++c) {
      const std::size_t i = std::size_t(r) * row_elems + c;
      if (!written[r]) {
        if (bf(ogot[i]) != 0.f) ++stray;
        continue;
      }
      max_abs = std::max(max_abs, double(std::fabs(bf(ogot[i]) - bf(oref[i]))));
    }
  }
  std::printf("dwd indexed_attend tiles=%d q0=%d k0=%d q1=%d k1=%d: max_abs=%.6g stray=%d\n",
              total_tiles, q0, k0, q1, k1, max_abs, stray);
  if (max_abs > 1.5e-2 || stray != 0) { std::fprintf(stderr, "indexed_attend FAILED\n"); std::exit(1); }
  hipFree(dq); hipFree(dk); hipFree(dv); hipFree(dout); hipFree(dqi); hipFree(dki); hipFree(dd);
  hipFree(dtw); hipFree(dtq);
}

static void run_unpatchify(int n_lat, int pt, int h, int w) {
  const float color_mean[3] = {-0.03f, -0.088f, -0.188f};
  const float color_std[3] = {0.458f, 0.448f, 0.45f};
  const std::size_t patch_elems = std::size_t(3) * pt * k_patch * k_patch;
  const std::size_t patches_n = std::size_t(n_lat) * h * w * patch_elems;
  const int img_h = h * k_patch, img_w = w * k_patch;
  const std::size_t pix_n = std::size_t(n_lat * pt) * img_h * img_w;
  std::mt19937 rng(5);
  std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
  std::vector<__hip_bfloat16> patches(patches_n);
  for (auto& v : patches) v = __hip_bfloat16(dist(rng));
  std::vector<std::uint8_t> ref(pix_n * 3);
  for (std::size_t pix = 0; pix < pix_n; ++pix) {
    const int px = int(pix % img_w);
    std::size_t rem = pix / img_w;
    const int py = int(rem % img_h), pf = int(rem / img_h);
    const std::size_t row = (std::size_t(pf / pt) * h + (py / k_patch)) * w + (px / k_patch);
    const __hip_bfloat16* pr = patches.data() + row * patch_elems;
    for (int c = 0; c < 3; ++c) {
      const int col = (((c * pt + (pf % pt)) * k_patch + (py % k_patch)) * k_patch) + (px % k_patch);
      const float v = std::min(std::max(bf(pr[col]) * color_std[c] + color_mean[c], -1.f), 1.f);
      ref[pix * 3 + c] = std::uint8_t(std::min(std::max(int(std::rintf((v * 0.5f + 0.5f) * 255.f)), 0), 255));
    }
  }
  __hip_bfloat16* dp = nullptr;
  std::uint8_t* drgb = nullptr;
  check(hipMalloc(&dp, patches_n * 2), "malloc patches");
  check(hipMalloc(&drgb, pix_n * 3), "malloc rgb");
  check(hipMemcpy(dp, patches.data(), patches_n * 2, hipMemcpyHostToDevice), "copy patches");
  unpatchify_rgb(dp, n_lat, h, w, pt, drgb, nullptr);
  check(hipDeviceSynchronize(), "unpatchify_rgb");
  std::vector<std::uint8_t> got(pix_n * 3);
  check(hipMemcpy(got.data(), drgb, got.size(), hipMemcpyDeviceToHost), "copy rgb");
  int max_diff = 0;
  for (std::size_t i = 0; i < got.size(); ++i)
    max_diff = std::max(max_diff, std::abs(int(got[i]) - int(ref[i])));
  std::printf("dwd unpatchify_rgb n_lat=%d pt=%d h=%d w=%d: max_channel_diff=%d\n", n_lat, pt, h, w, max_diff);
  if (max_diff > 1) { std::fprintf(stderr, "unpatchify_rgb FAILED\n"); std::exit(1); }
  hipFree(dp); hipFree(drgb);
}

int main() {
  test_project_norm_params();
  test_expand_permute();
  test_build_block_rope();
  test_split_rms_rope_qkv();
  test_indexed_attend();
  run_unpatchify(1, k_first_t, 3, 4);
  run_unpatchify(2, k_patch_t, 3, 4);
  std::printf("DWD SMOKE OK\n");
  return 0;
}
