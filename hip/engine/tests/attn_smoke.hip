// Numerical check of the H3 DiT dense non-causal attention (QK RMSNorm + packed
// bf16 RoPE) against a CPU reference implementing the upstream formulation.
#include "kernels/attn/attn.h"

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

using namespace tela::attn;

static void check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP error in %s: %s\n", what, hipGetErrorString(e));
    std::exit(2);
  }
}

static float bf16_bits_to_float(uint16_t bits) {
  uint32_t u = uint32_t(bits) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

static float load_bf16(const std::vector<__hip_bfloat16>& v, std::size_t i) {
  return static_cast<float>(v[i]);
}

// Full per-lane norm/rope using the whole 128-wide row so partner values exist.
static void norm_rope_row_cpu(const std::vector<__hip_bfloat16>& qkv_row_128,
                              const std::vector<__hip_bfloat16>& norm,
                              const std::vector<__hip_bfloat16>& rope, float eps, int e,
                              float (&out)[128]) {
  float normed[128];
  float ss = 0.0f;
  for (int i = 0; i < 128; ++i) { const float v = load_bf16(qkv_row_128, i); ss += v * v; }
  const float r = 1.0f / std::sqrt(ss / 128.0f + eps);
  for (int i = 0; i < 128; ++i)
    normed[i] = load_bf16(qkv_row_128, i) * r * load_bf16(norm, i);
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
      const float a = bf16_bits_to_float(uint16_t(word & 0xffffu));
      const float b = bf16_bits_to_float(uint16_t(word >> 16));
      const float ni = normed[4 * lane + i];
      const float mi = normed[4 * partner + i];
      out[4 * lane + i] = is_low ? a * ni + b * mi : a * mi + b * ni;
    }
  }
}

int main() {
  constexpr int ROWS = 24, HEADS = 2, D = 128;
  std::mt19937 rng(101);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::uniform_real_distribution<float> cdist(-1.0f, 1.0f);
  std::vector<__hip_bfloat16> qkv(std::size_t(ROWS) * 3 * HEADS * D);
  for (auto& v : qkv) v = __hip_bfloat16(dist(rng));
  std::vector<__hip_bfloat16> qn(D), kn(D), rope(std::size_t(ROWS) * 192);
  for (auto& v : qn) v = __hip_bfloat16(0.5f + 0.5f * std::fabs(dist(rng)));
  for (auto& v : kn) v = __hip_bfloat16(0.5f + 0.5f * std::fabs(dist(rng)));
  for (auto& v : rope) v = __hip_bfloat16(cdist(rng));

  __hip_bfloat16 *dqkv = nullptr, *dqn = nullptr, *dkn = nullptr, *drope = nullptr, *dout = nullptr;
  const std::size_t qkv_n = qkv.size(), out_n = std::size_t(ROWS) * HEADS * D;
  check(hipMalloc(&dqkv, qkv_n * 2), "malloc qkv");
  check(hipMalloc(&dqn, D * 2), "malloc qn");
  check(hipMalloc(&dkn, D * 2), "malloc kn");
  check(hipMalloc(&drope, rope.size() * 2), "malloc rope");
  check(hipMalloc(&dout, out_n * 2), "malloc out");
  check(hipMemcpy(dqkv, qkv.data(), qkv_n * 2, hipMemcpyHostToDevice), "copy qkv");
  check(hipMemcpy(dqn, qn.data(), D * 2, hipMemcpyHostToDevice), "copy qn");
  check(hipMemcpy(dkn, kn.data(), D * 2, hipMemcpyHostToDevice), "copy kn");
  check(hipMemcpy(drope, rope.data(), rope.size() * 2, hipMemcpyHostToDevice), "copy rope");

  Args args{};
  args.qkv = dqkv; args.q_norm = dqn; args.k_norm = dkn; args.rope = drope;
  args.eps = 1e-6f; args.rows = ROWS; args.heads = HEADS;
  args.path = Path::mma_int8_f16; args.out = dout;
  Plan plan{};
  plan.keys = Keys::all;
  plan.rows.active_rows = ROWS;
  plan.rows.reuse = Reuse::none;
  attend(args, plan, nullptr);
  check(hipDeviceSynchronize(), "attend");
  std::vector<__hip_bfloat16> out(out_n);
  check(hipMemcpy(out.data(), dout, out_n * 2, hipMemcpyDeviceToHost), "copy out");

  // Exercise the V8 INT8 fallback with a nontrivial logical-to-engine order.
  std::vector<std::int32_t> order(HEADS * ROWS);
  for (int h = 0; h < HEADS; ++h)
    for (int r = 0; r < ROWS; ++r) order[h * ROWS + r] = ROWS - 1 - r;
  std::int32_t* d_order = nullptr;
  check(hipMalloc(&d_order, order.size() * sizeof(std::int32_t)), "malloc V8 order");
  check(hipMemcpy(d_order, order.data(), order.size() * sizeof(std::int32_t), hipMemcpyHostToDevice), "copy V8 order");
  args.workspace_bytes = v8_dense_workspace_bytes(ROWS, HEADS);
  check(hipMalloc(&args.workspace, args.workspace_bytes), "malloc V8 workspace");
  plan.keys = Keys::v8_dense;
  plan.order = d_order;
  attend(args, plan, nullptr);
  std::vector<__hip_bfloat16> out_v8(out_n);
  check(hipMemcpy(out_v8.data(), dout, out_n * 2, hipMemcpyDeviceToHost), "copy V8 out");
  check(hipFree(args.workspace), "free V8 workspace");
  check(hipFree(d_order), "free V8 order");

  // CPU reference: full non-causal attention with the exact norm+rope.
  std::vector<float> qhat(std::size_t(ROWS) * HEADS * D), khat(std::size_t(ROWS) * HEADS * D);
  const int width = HEADS * D;
  for (int r = 0; r < ROWS; ++r) {
    for (int h = 0; h < HEADS; ++h) {
      std::vector<__hip_bfloat16> qrow(D), krow(D);
      for (int d = 0; d < D; ++d) {
        qrow[d] = qkv[std::size_t(r) * (3 * width) + h * D + d];
        krow[d] = qkv[std::size_t(r) * (3 * width) + width + h * D + d];
      }
      float qo[D], ko[D];
      norm_rope_row_cpu(qrow, qn, rope, 1e-6f, r, qo);
      norm_rope_row_cpu(krow, kn, rope, 1e-6f, r, ko);
      for (int d = 0; d < D; ++d) {
        qhat[(std::size_t(r) * HEADS + h) * D + d] = qo[d];
        khat[(std::size_t(r) * HEADS + h) * D + d] = ko[d];
      }
    }
  }
  double max_rel = 0.0, max_abs = 0.0, max_abs_v8 = 0.0;
  const double scale = 1.0 / std::sqrt(double(D));
  for (int r = 0; r < ROWS; ++r) {
    for (int h = 0; h < HEADS; ++h) {
      std::vector<double> scores(ROWS);
      double mx = -1e300;
      for (int kt = 0; kt < ROWS; ++kt) {
        double dot = 0.0;
        for (int d = 0; d < D; ++d)
          dot += double(qhat[(std::size_t(r) * HEADS + h) * D + d]) *
                 double(khat[(std::size_t(kt) * HEADS + h) * D + d]);
        scores[kt] = dot * scale;
        mx = std::max(mx, scores[kt]);
      }
      double sum = 0.0;
      for (int kt = 0; kt < ROWS; ++kt) { scores[kt] = std::exp(scores[kt] - mx); sum += scores[kt]; }
      for (int d = 0; d < D; ++d) {
        double acc = 0.0;
        for (int kt = 0; kt < ROWS; ++kt) {
          const __hip_bfloat16 vv = qkv[std::size_t(kt) * (3 * width) + 2 * width + h * D + d];
          acc += scores[kt] * double(static_cast<float>(vv));
        }
        const double ref = acc / sum;
        const double got = static_cast<float>(out[(std::size_t(r) * HEADS + h) * D + d]);
        const double got_v8 = static_cast<float>(out_v8[(std::size_t(r) * HEADS + h) * D + d]);
        if (!std::isfinite(got_v8)) { std::fprintf(stderr, "V8 returned a non-finite value\n"); return 1; }
        max_abs_v8 = std::max(max_abs_v8, std::fabs(got_v8 - ref));
        const double a = std::fabs(got - ref);
        max_abs = std::max(max_abs, a);
        max_rel = std::max(max_rel, a / std::max(1e-3, std::fabs(ref)));
      }
    }
  }
  // Also compute a causal reference for query row 0 to prove the GPU matched the
  // non-causal formulation rather than a causal substitution.
  double causal_diff = 0.0;
  {
    std::vector<double> scores(1);
    double mx = -1e300;
    double dot0 = 0.0;
    for (int d = 0; d < D; ++d)
      dot0 += double(qhat[0 * D + d]) * double(khat[0 * D + d]);
    scores[0] = dot0 * scale;
    mx = scores[0];
    scores[0] = std::exp(scores[0] - mx);
    double sum = scores[0];
    for (int d = 0; d < D; ++d) {
      const double ref_c = scores[0] / sum * double(static_cast<float>(qkv[2 * width + d]));
      const double got = static_cast<float>(out[d]);
      causal_diff = std::max(causal_diff, std::fabs(got - ref_c));
    }
  }
  std::printf("H3 dense full non-causal attention rows=%d heads=%d D=%d: max_abs=%.6g max_rel=%.6g causal_ref_diff=%.6g\n",
              ROWS, HEADS, D, max_abs, max_rel, causal_diff);
  std::printf("H3 V8 INT8 dense with reordered rows: max_abs=%.6g\n", max_abs_v8);
  hipFree(dqkv); hipFree(dqn); hipFree(dkn); hipFree(drope); hipFree(dout);
  if (max_abs > 5e-3 || causal_diff < 1e-2 || max_abs_v8 > 5e-2) {
    std::fprintf(stderr, "attention FAILED\n");
    return 1;
  }
  std::printf("ATTN SMOKE OK\n");
  return 0;
}
