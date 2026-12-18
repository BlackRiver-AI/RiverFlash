// Numerical check of the HIP tela::flash::attend implementation against a CPU
// reference for GQA causal/full, segments, prefix KV, key bias, QK norm/RoPE,
// including partial RoPE (rope_pairs=24 of D=64 as used by the video VAE).
#include "kernels/flash/flash.h"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace tela::flash;

static void check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP error in %s: %s\n", what, hipGetErrorString(e));
    std::exit(2);
  }
}

struct HostCase {
  int D = 64, q_heads = 4, kv_heads = 2, rope_pairs = 24;
  int rows = 0;
  std::vector<__hip_bfloat16> q, k, v;  // separate logical buffers [rows][heads][D]
  std::vector<__hip_bfloat16> qn, kn;
  std::vector<float2> rope;
  std::vector<float> bias;
  int bias_row0 = 0, bias_row1 = 0;

  int q_width() const { return q_heads * D; }
  int kv_width() const { return kv_heads * D; }
  int qkv_row() const { return q_heads * D + 2 * kv_heads * D; }

  void init_packed(int rows_, int D_, int qh, int kvh, int rp, unsigned seed) {
    D = D_; q_heads = qh; kv_heads = kvh; rope_pairs = rp; rows = rows_;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    q.resize(std::size_t(rows) * q_width());
    k.resize(std::size_t(rows) * kv_width());
    v.resize(std::size_t(rows) * kv_width());
    for (auto& x : q) x = __hip_bfloat16(dist(rng));
    for (auto& x : k) x = __hip_bfloat16(dist(rng));
    for (auto& x : v) x = __hip_bfloat16(dist(rng));
    qn.resize(D); kn.resize(D);
    for (auto& x : qn) x = __hip_bfloat16(0.5f + 0.5f * std::fabs(dist(rng)));
    for (auto& x : kn) x = __hip_bfloat16(0.5f + 0.5f * std::fabs(dist(rng)));
    rope.resize(std::size_t(rows) * std::max(1, rope_pairs));
    for (auto& x : rope) x = float2{dist(rng), dist(rng)};
  }

  std::vector<__hip_bfloat16> packed_qkv(const std::vector<__hip_bfloat16>& qq,
                                         const std::vector<__hip_bfloat16>& kk,
                                         const std::vector<__hip_bfloat16>& vv) const {
    const int qw = q_width(), kw = kv_width();
    std::vector<__hip_bfloat16> out(std::size_t(rows) * qkv_row());
    for (int r = 0; r < rows; ++r) {
      auto* dst = out.data() + std::size_t(r) * qkv_row();
      std::copy(qq.begin() + std::size_t(r) * qw, qq.begin() + std::size_t(r + 1) * qw, dst);
      std::copy(kk.begin() + std::size_t(r) * kw, kk.begin() + std::size_t(r + 1) * kw, dst + qw);
      std::copy(vv.begin() + std::size_t(r) * kw, vv.begin() + std::size_t(r + 1) * kw, dst + qw + kw);
    }
    return out;
  }

  // CPU prepare: norm + rope on a [rows][heads][D] buffer (in place).
  static void prepare_rows(std::vector<__hip_bfloat16>& x, int rows, int heads, int D, int rope_pairs,
                           const std::vector<__hip_bfloat16>& norm, const std::vector<float2>& rope, float eps) {
    for (int r = 0; r < rows; ++r) {
      for (int h = 0; h < heads; ++h) {
        auto* p = x.data() + (std::size_t(r) * heads + h) * D;
        float ss = 0.f;
        for (int d = 0; d < D; ++d) {
          const float f = float(p[d]);
          ss += f * f;
        }
        const float inv = 1.f / std::sqrt(ss / float(D) + eps);
        std::vector<float> n(D);
        for (int d = 0; d < D; ++d) n[d] = float(p[d]) * inv * float(norm[d]);
        for (int d = 0; d < D; ++d) {
          float o;
          if (rope_pairs > 0 && d < rope_pairs) {
            const float2 cs = rope[std::size_t(r) * rope_pairs + d];
            o = n[d] * cs.x - n[d + rope_pairs] * cs.y;
          } else if (rope_pairs > 0 && d < 2 * rope_pairs) {
            const float2 cs = rope[std::size_t(r) * rope_pairs + (d - rope_pairs)];
            o = n[d - rope_pairs] * cs.y + n[d] * cs.x;
          } else {
            o = n[d];
          }
          p[d] = __hip_bfloat16(o);
        }
      }
    }
  }
};

// Reference attention on one query segment [seg_begin, seg_end) with optional
// prefix K/V and per-key bias; q/k/v are already prepared.
static std::vector<float> ref_segment(const HostCase& c, const std::vector<__hip_bfloat16>& q,
                                      const std::vector<__hip_bfloat16>& k,
                                      const std::vector<__hip_bfloat16>& v,
                                      const std::vector<__hip_bfloat16>& pk,
                                      const std::vector<__hip_bfloat16>& pv, int prefix_rows,
                                      int seg_begin, int seg_end, bool causal, const float* bias, int bias_r0,
                                      int bias_r1) {
  const int D = c.D, qh = c.q_heads, kvh = c.kv_heads;
  std::vector<float> out(std::size_t(c.rows) * qh * D, 0.f);
  const int ratio = qh / kvh;
  const int seg_len = seg_end - seg_begin;
  for (int ql = 0; ql < seg_len; ++ql) {
    const int qg = seg_begin + ql;
    for (int h = 0; h < qh; ++h) {
      const int kh = h / ratio;
      std::vector<double> scores;
      std::vector<const __hip_bfloat16*> vptrs;
      for (int p = 0; p < prefix_rows; ++p) {
        double dot = 0.0;
        const auto* qp = q.data() + (std::size_t(qg) * qh + h) * D;
        const auto* kp = pk.data() + (std::size_t(kh) * prefix_rows + p) * D;
        for (int d = 0; d < D; ++d) dot += double(float(qp[d])) * double(float(kp[d]));
        double s = dot / std::sqrt(double(D));
        if (bias && qg >= bias_r0 && qg < bias_r1) s += double(bias[p]);
        scores.push_back(s);
        vptrs.push_back(pv.data() + (std::size_t(kh) * prefix_rows + p) * D);
      }
      for (int kl = 0; kl < seg_len; ++kl) {
        if (causal && kl > ql) continue;
        double dot = 0.0;
        const auto* qp = q.data() + (std::size_t(qg) * qh + h) * D;
        const auto* kp = k.data() + (std::size_t(seg_begin + kl) * kvh + kh) * D;
        for (int d = 0; d < D; ++d) dot += double(float(qp[d])) * double(float(kp[d]));
        double s = dot / std::sqrt(double(D));
        if (bias && qg >= bias_r0 && qg < bias_r1) s += double(bias[prefix_rows + kl]);
        scores.push_back(s);
        vptrs.push_back(v.data() + (std::size_t(seg_begin + kl) * kvh + kh) * D);
      }
      double mx = -1e300;
      for (double s : scores) mx = std::max(mx, s);
      double sum = 0.0;
      for (double& s : scores) { s = std::exp(s - mx); sum += s; }
      for (int d = 0; d < D; ++d) {
        double acc = 0.0;
        for (std::size_t j = 0; j < scores.size(); ++j) acc += scores[j] * double(float(vptrs[j][d]));
        out[(std::size_t(qg) * qh + h) * D + d] = float(acc / sum);
      }
    }
  }
  return out;
}

static double max_abs_diff(const std::vector<float>& got_bf16_as_float, const std::vector<float>& ref) {
  double m = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) m = std::max(m, std::fabs(got_bf16_as_float[i] - double(ref[i])));
  return m;
}

// Test A: packed QKV, GQA, causal and full, QK norm+rope (partial 24/64).
static bool test_packed_gqa(bool causal) {
  HostCase c;
  c.init_packed(15, 64, 4, 2, 24, causal ? 11 : 12);
  auto qkv = c.packed_qkv(c.q, c.k, c.v);
  auto qkv_h = qkv;
  const std::size_t n = qkv.size();

  __hip_bfloat16 *dqkv = nullptr, *dqn = nullptr, *dkn = nullptr, *dout = nullptr;
  float2* drope = nullptr;
  check(hipMalloc(&dqkv, n * 2), "malloc qkv");
  check(hipMalloc(&dqn, c.D * 2), "malloc qn");
  check(hipMalloc(&dkn, c.D * 2), "malloc kn");
  check(hipMalloc(&drope, c.rope.size() * sizeof(float2)), "malloc rope");
  check(hipMalloc(&dout, std::size_t(c.rows) * c.q_width() * 2), "malloc out");
  check(hipMemcpy(dqkv, qkv.data(), n * 2, hipMemcpyHostToDevice), "copy qkv");
  check(hipMemcpy(dqn, c.qn.data(), c.D * 2, hipMemcpyHostToDevice), "copy qn");
  check(hipMemcpy(dkn, c.kn.data(), c.D * 2, hipMemcpyHostToDevice), "copy kn");
  check(hipMemcpy(drope, c.rope.data(), c.rope.size() * sizeof(float2), hipMemcpyHostToDevice), "copy rope");

  Args a{};
  // packed_qkv contract: q at row offset, k at +q_width, v at +q_width+kv_width, row stride = full row.
  a.q = dqkv;
  a.k = dqkv + c.q_width();
  a.v = dqkv + c.q_width() + c.kv_width();
  a.row_stride = c.qkv_row();
  a.head_stride = c.D;
  a.rows = c.rows;
  a.q_heads = c.q_heads;
  a.kv_heads = c.kv_heads;
  a.head_dim = c.D;
  a.norm = Norm::rms_weight;
  a.q_norm = dqn;
  a.k_norm = dkn;
  a.eps = 1e-6f;
  a.rope = drope;
  a.rope_pairs = c.rope_pairs;
  a.mask = causal ? Mask::causal : Mask::full;
  a.out = dout;
  attend(a, nullptr);
  check(hipDeviceSynchronize(), "sync");

  std::vector<__hip_bfloat16> out(std::size_t(c.rows) * c.q_width());
  check(hipMemcpy(out.data(), dout, out.size() * 2, hipMemcpyDeviceToHost), "copy out");

  HostCase::prepare_rows(c.q, c.rows, c.q_heads, c.D, c.rope_pairs, c.qn, c.rope, 1e-6f);
  HostCase::prepare_rows(c.k, c.rows, c.kv_heads, c.D, c.rope_pairs, c.kn, c.rope, 1e-6f);
  auto ref = ref_segment(c, c.q, c.k, c.v, {}, {}, 0, 0, c.rows, causal, nullptr, 0, 0);
  std::vector<float> got(out.size());
  for (std::size_t i = 0; i < out.size(); ++i) got[i] = float(out[i]);
  const double diff = max_abs_diff(got, ref);
  double ref_max = 0.0;
  for (float v : ref) ref_max = std::max(ref_max, double(std::fabs(v)));
  std::printf("flash packed GQA D=64 qh=4 kv=2 rope=24 %s: max_abs=%.6g (ref max %.3g)\n",
              causal ? "causal" : "full", diff, ref_max);
  hipFree(dqkv); hipFree(dqn); hipFree(dkn); hipFree(drope); hipFree(dout);
  return diff < 5e-3;
}

// Test B: prefix write_kv + segmented clip pass (causal and full) + D=72 vision-like.
struct PrefixTestResult { double diff = 1e9; double kv_diff = 1e9; };

static PrefixTestResult test_prefix_segments(bool causal, bool full_rope, int D, int rope_pairs, int qh, int kvh,
                                             unsigned seed) {
  constexpr int P = 5, SEG1 = 3, SEG2 = 4;
  const int R = SEG1 + SEG2;
  HostCase pre, clip;
  pre.init_packed(P, D, qh, kvh, rope_pairs, seed);
  clip.init_packed(R, D, qh, kvh, rope_pairs, seed + 1);
  auto pre_qkv = pre.packed_qkv(pre.q, pre.k, pre.v);
  auto clip_qkv = clip.packed_qkv(clip.q, clip.k, clip.v);

  // Shared norm weights/rope tables; q/k/v separate logical rows.
  __hip_bfloat16 *dpre = nullptr, *dqn = nullptr, *dkn = nullptr, *dclip = nullptr, *dcache = nullptr,
                  *dpre_out = nullptr, *dclip_out = nullptr;
  float2 *drope_pre = nullptr, *drope_clip = nullptr;
  std::vector<int32_t> segs = {0, SEG1, SEG1 + SEG2};
  int32_t* dsegs = nullptr;
  check(hipMalloc(&dpre, pre_qkv.size() * 2), "pre");
  check(hipMalloc(&dclip, clip_qkv.size() * 2), "clip");
  check(hipMalloc(&dcache, std::size_t(2) * kvh * P * D * 2), "cache");
  check(hipMalloc(&dqn, D * 2), "qn");
  check(hipMalloc(&dkn, D * 2), "kn");
  check(hipMalloc(&drope_pre, std::size_t(P) * rope_pairs * sizeof(float2)), "rope pre");
  check(hipMalloc(&drope_clip, std::size_t(R) * rope_pairs * sizeof(float2)), "rope clip");
  check(hipMalloc(&dsegs, segs.size() * sizeof(int32_t)), "segs");
  check(hipMalloc(&dpre_out, std::size_t(P) * qh * D * 2), "pre out");
  check(hipMalloc(&dclip_out, std::size_t(R) * qh * D * 2), "clip out");
  check(hipMemcpy(dpre, pre_qkv.data(), pre_qkv.size() * 2, hipMemcpyHostToDevice), "copy pre");
  check(hipMemcpy(dclip, clip_qkv.data(), clip_qkv.size() * 2, hipMemcpyHostToDevice), "copy clip");
  check(hipMemcpy(dqn, pre.qn.data(), D * 2, hipMemcpyHostToDevice), "copy qn");
  check(hipMemcpy(dkn, pre.kn.data(), D * 2, hipMemcpyHostToDevice), "copy kn");
  check(hipMemcpy(drope_pre, pre.rope.data(), pre.rope.size() * sizeof(float2), hipMemcpyHostToDevice), "rope pre");
  check(hipMemcpy(drope_clip, clip.rope.data(), clip.rope.size() * sizeof(float2), hipMemcpyHostToDevice), "rope clip");
  check(hipMemcpy(dsegs, segs.data(), segs.size() * sizeof(int32_t), hipMemcpyHostToDevice), "segs");

  // Prefix pass: prepare+attention+cache write. Its attention output isn't used.
  {
    Args a{};
    a.q = dpre;
    a.k = dpre + qh * D;
    a.v = dpre + (qh + kvh) * D;
    a.row_stride = pre.qkv_row();
    a.head_stride = D;
    a.rows = P;
    a.q_heads = qh;
    a.kv_heads = kvh;
    a.head_dim = D;
    a.norm = Norm::rms_weight;
    a.q_norm = dqn;
    a.k_norm = dkn;
    a.eps = 1e-6f;
    a.rope = drope_pre;
    a.rope_pairs = rope_pairs;
    a.mask = Mask::causal;
    a.write_kv(dcache);
    a.out = dpre_out;
    attend(a, nullptr);
  }
  // Clip pass with segments + prefix.
  {
    Args a{};
    a.q = dclip;
    a.k = dclip + qh * D;
    a.v = dclip + (qh + kvh) * D;
    a.row_stride = clip.qkv_row();
    a.head_stride = D;
    a.rows = R;
    a.q_heads = qh;
    a.kv_heads = kvh;
    a.head_dim = D;
    a.norm = Norm::rms_weight;
    a.q_norm = dqn;
    a.k_norm = dkn;
    a.eps = 1e-6f;
    a.rope = drope_clip;
    a.rope_pairs = rope_pairs;
    a.mask = causal ? Mask::causal : Mask::full;
    a.with_segments(dsegs, 2);
    a.prefix_kv(dcache, P);
    a.out = dclip_out;
    attend(a, nullptr);
  }
  check(hipDeviceSynchronize(), "sync2");

  std::vector<__hip_bfloat16> got(R * qh * D);
  check(hipMemcpy(got.data(), dclip_out, got.size() * 2, hipMemcpyDeviceToHost), "copy clip out");
  std::vector<__hip_bfloat16> cache(std::size_t(2) * kvh * P * D);
  check(hipMemcpy(cache.data(), dcache, cache.size() * 2, hipMemcpyDeviceToHost), "copy cache");

  // CPU reference.
  HostCase::prepare_rows(pre.q, P, qh, D, rope_pairs, pre.qn, pre.rope, 1e-6f);
  HostCase::prepare_rows(pre.k, P, kvh, D, rope_pairs, pre.kn, pre.rope, 1e-6f);
  HostCase::prepare_rows(clip.q, R, qh, D, rope_pairs, pre.qn, clip.rope, 1e-6f);
  HostCase::prepare_rows(clip.k, R, kvh, D, rope_pairs, pre.kn, clip.rope, 1e-6f);

  // Check cache layout: K prepared into [kv_heads][P][D], V copied into [kv_heads][P][D] after.
  double kv_diff = 0.0;
  for (int h = 0; h < kvh; ++h) {
    for (int r = 0; r < P; ++r) {
      for (int d = 0; d < D; ++d) {
        const float gotk = float(cache[(std::size_t(h) * P + r) * D + d]);
        const float refk = float(pre.k[(std::size_t(r) * kvh + h) * D + d]);
        const float gotv = float(cache[(std::size_t(kvh + h) * P + r) * D + d]);
        const float refv = float(pre.v[(std::size_t(r) * kvh + h) * D + d]);
        kv_diff = std::max(kv_diff, double(std::fabs(gotk - refk)));
        kv_diff = std::max(kv_diff, double(std::fabs(gotv - refv)));
      }
    }
  }

  // Build prefix cache layout [kv_heads][P][D] for the reference.
  std::vector<__hip_bfloat16> pk_cache(std::size_t(kvh) * P * D), pv_cache(std::size_t(kvh) * P * D);
  for (int h = 0; h < kvh; ++h)
    for (int r = 0; r < P; ++r)
      for (int d = 0; d < D; ++d) {
        pk_cache[(std::size_t(h) * P + r) * D + d] = pre.k[(std::size_t(r) * kvh + h) * D + d];
        pv_cache[(std::size_t(h) * P + r) * D + d] = pre.v[(std::size_t(r) * kvh + h) * D + d];
      }

  // Build reference over both segments.
  std::vector<float> ref(R * qh * D, 0.f);
  auto part1 = ref_segment(clip, clip.q, clip.k, clip.v, pk_cache, pv_cache, P, 0, SEG1, causal, nullptr, 0, 0);
  auto part2 = ref_segment(clip, clip.q, clip.k, clip.v, pk_cache, pv_cache, P, SEG1, SEG1 + SEG2, causal, nullptr, 0, 0);
  for (int r = 0; r < SEG1; ++r)
    for (int i = 0; i < qh * D; ++i) ref[std::size_t(r) * qh * D + i] = part1[std::size_t(r) * qh * D + i];
  for (int r = SEG1; r < R; ++r)
    for (int i = 0; i < qh * D; ++i) ref[std::size_t(r) * qh * D + i] = part2[std::size_t(r) * qh * D + i];
  std::vector<float> got_f(got.size());
  for (std::size_t i = 0; i < got.size(); ++i) got_f[i] = float(got[i]);
  PrefixTestResult result;
  result.diff = max_abs_diff(got_f, ref);
  result.kv_diff = kv_diff;
  std::printf("flash prefix+segments D=%d rope=%d qh=%d kv=%d %s: out_abs=%.6g kv_abs=%.6g\n", D, rope_pairs, qh,
              kvh, causal ? "causal" : "full", result.diff, result.kv_diff);
  (void)full_rope;
  hipFree(dpre); hipFree(dclip); hipFree(dcache); hipFree(dqn); hipFree(dkn); hipFree(drope_pre);
  hipFree(drope_clip); hipFree(dsegs); hipFree(dpre_out); hipFree(dclip_out);
  return result;
}

// Test C: key bias (ln w) on prefix + single segment, bias active only for a row range.
static double test_key_bias() {
  constexpr int D = 64, qh = 4, kvh = 2, P = 4, R = 6, rope_pairs = 24;
  HostCase pre, clip;
  pre.init_packed(P, D, qh, kvh, rope_pairs, 77);
  clip.init_packed(R, D, qh, kvh, rope_pairs, 78);
  auto pre_qkv = pre.packed_qkv(pre.q, pre.k, pre.v);
  auto clip_qkv = clip.packed_qkv(clip.q, clip.k, clip.v);
  std::vector<float> bias(P + R);
  for (auto& b : bias) b = -0.3f + 0.12f * float(&b - bias.data());

  __hip_bfloat16 *dpre = nullptr, *dclip = nullptr, *dqn = nullptr, *dkn = nullptr, *dcache = nullptr,
                  *dpre_out = nullptr, *dclip_out = nullptr;
  float2 *drope_pre = nullptr, *drope_clip = nullptr;
  float* dbias = nullptr;
  check(hipMalloc(&dpre, pre_qkv.size() * 2), "b pre");
  check(hipMalloc(&dclip, clip_qkv.size() * 2), "b clip");
  check(hipMalloc(&dqn, D * 2), "b qn");
  check(hipMalloc(&dkn, D * 2), "b kn");
  check(hipMalloc(&dcache, std::size_t(2) * kvh * P * D * 2), "b cache");
  check(hipMalloc(&dpre_out, std::size_t(P) * qh * D * 2), "b preo");
  check(hipMalloc(&dclip_out, std::size_t(R) * qh * D * 2), "b clipo");
  check(hipMalloc(&drope_pre, pre.rope.size() * sizeof(float2)), "b rope pre");
  check(hipMalloc(&drope_clip, clip.rope.size() * sizeof(float2)), "b rope clip");
  check(hipMalloc(&dbias, bias.size() * sizeof(float)), "b bias");
  check(hipMemcpy(dpre, pre_qkv.data(), pre_qkv.size() * 2, hipMemcpyHostToDevice), "b cp pre");
  check(hipMemcpy(dclip, clip_qkv.data(), clip_qkv.size() * 2, hipMemcpyHostToDevice), "b cp clip");
  check(hipMemcpy(dqn, pre.qn.data(), D * 2, hipMemcpyHostToDevice), "b cp qn");
  check(hipMemcpy(dkn, pre.kn.data(), D * 2, hipMemcpyHostToDevice), "b cp kn");
  check(hipMemcpy(drope_pre, pre.rope.data(), pre.rope.size() * sizeof(float2), hipMemcpyHostToDevice), "b cp rp");
  check(hipMemcpy(drope_clip, clip.rope.data(), clip.rope.size() * sizeof(float2), hipMemcpyHostToDevice), "b cp rc");
  check(hipMemcpy(dbias, bias.data(), bias.size() * sizeof(float), hipMemcpyHostToDevice), "b cp bias");

  {
    Args a{};
    a.q = dpre; a.k = dpre + qh * D; a.v = dpre + (qh + kvh) * D;
    a.row_stride = pre.qkv_row(); a.head_stride = D; a.rows = P;
    a.q_heads = qh; a.kv_heads = kvh; a.head_dim = D;
    a.norm = Norm::rms_weight; a.q_norm = dqn; a.k_norm = dkn; a.eps = 1e-6f;
    a.rope = drope_pre; a.rope_pairs = rope_pairs; a.mask = Mask::causal;
    a.write_kv(dcache); a.out = dpre_out;
    attend(a, nullptr);
  }
  const int br0 = 1, br1 = 4;
  {
    Args a{};
    a.q = dclip; a.k = dclip + qh * D; a.v = dclip + (qh + kvh) * D;
    a.row_stride = clip.qkv_row(); a.head_stride = D; a.rows = R;
    a.q_heads = qh; a.kv_heads = kvh; a.head_dim = D;
    a.norm = Norm::rms_weight; a.q_norm = dqn; a.k_norm = dkn; a.eps = 1e-6f;
    a.rope = drope_clip; a.rope_pairs = rope_pairs; a.mask = Mask::causal;
    a.prefix_kv(dcache, P);
    a.logit_bias(dbias, br0, br1);
    a.out = dclip_out;
    attend(a, nullptr);
  }
  check(hipDeviceSynchronize(), "b sync");
  std::vector<__hip_bfloat16> got(R * qh * D);
  check(hipMemcpy(got.data(), dclip_out, got.size() * 2, hipMemcpyDeviceToHost), "b copy");

  HostCase::prepare_rows(pre.q, P, qh, D, rope_pairs, pre.qn, pre.rope, 1e-6f);
  HostCase::prepare_rows(pre.k, P, kvh, D, rope_pairs, pre.kn, pre.rope, 1e-6f);
  HostCase::prepare_rows(clip.q, R, qh, D, rope_pairs, pre.qn, clip.rope, 1e-6f);
  HostCase::prepare_rows(clip.k, R, kvh, D, rope_pairs, pre.kn, clip.rope, 1e-6f);
  std::vector<__hip_bfloat16> pk_cache(std::size_t(kvh) * P * D), pv_cache(std::size_t(kvh) * P * D);
  for (int h = 0; h < kvh; ++h)
    for (int r = 0; r < P; ++r)
      for (int d = 0; d < D; ++d) {
        pk_cache[(std::size_t(h) * P + r) * D + d] = pre.k[(std::size_t(r) * kvh + h) * D + d];
        pv_cache[(std::size_t(h) * P + r) * D + d] = pre.v[(std::size_t(r) * kvh + h) * D + d];
      }
  auto ref = ref_segment(clip, clip.q, clip.k, clip.v, pk_cache, pv_cache, P, 0, R, true, bias.data(), br0, br1);
  std::vector<float> got_f(got.size());
  for (std::size_t i = 0; i < got.size(); ++i) got_f[i] = float(got[i]);
  const double diff = max_abs_diff(got_f, ref);
  std::printf("flash key_bias prefix D=64: max_abs=%.6g\n", diff);
  hipFree(dpre); hipFree(dclip); hipFree(dqn); hipFree(dkn); hipFree(dcache); hipFree(dpre_out);
  hipFree(dclip_out); hipFree(drope_pre); hipFree(drope_clip); hipFree(dbias);
  return diff;
}

int main() {
  bool ok = true;
  ok &= test_packed_gqa(true);
  ok &= test_packed_gqa(false);
  auto r1 = test_prefix_segments(true, true, 64, 32, 4, 2, 31);
  ok &= r1.diff < 5e-3 && r1.kv_diff < 1e-3;
  auto r2 = test_prefix_segments(false, true, 64, 32, 4, 2, 41);
  ok &= r2.diff < 5e-3 && r2.kv_diff < 1e-3;
  auto r3 = test_prefix_segments(true, true, 72, 36, 4, 4, 51);  // vision head_dim 72
  ok &= r3.diff < 5e-3 && r3.kv_diff < 1e-3;
  auto r4 = test_prefix_segments(true, false, 128, 64, 4, 2, 61);  // Qwen3-VL head_dim 128
  ok &= r4.diff < 5e-3 && r4.kv_diff < 1e-3;
  ok &= test_key_bias() < 5e-3;
  if (!ok) {
    std::fprintf(stderr, "FLASH SMOKE FAILED\n");
    return 1;
  }
  std::printf("FLASH SMOKE OK\n");
  return 0;
}
