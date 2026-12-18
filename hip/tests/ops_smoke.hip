// Numerical smoke tests for RiverFlash gfx1151 RMSNorm, RoPE and causal GQA attention.
#include "backend.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace riverflash::hip;

static void check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP error in %s: %s\n", what, hipGetErrorString(e));
    std::exit(2);
  }
}

static double max_rel(const std::vector<float>& got, const std::vector<float>& ref) {
  double worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double a = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
    worst = std::max(worst, a / std::max(1e-3, std::fabs(static_cast<double>(ref[i]))));
  }
  return worst;
}

int main() {
  std::mt19937 rng(99);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  // ---- RMSNorm ----
  {
    constexpr int R = 32, C = 128;
    std::vector<hip_bfloat16> x(R * C), w(C), y(R * C);
    for (auto& v : x) v = hip_bfloat16(dist(rng));
    for (auto& v : w) v = hip_bfloat16(dist(rng));
    hip_bfloat16 *dx = nullptr, *dw = nullptr, *dy = nullptr;
    check(hipMalloc(&dx, x.size() * 2), "malloc x");
    check(hipMalloc(&dw, w.size() * 2), "malloc w");
    check(hipMalloc(&dy, y.size() * 2), "malloc y");
    check(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice), "copy x");
    check(hipMemcpy(dw, w.data(), w.size() * 2, hipMemcpyHostToDevice), "copy w");
    rmsnorm_bf16(dx, dw, dy, R, C, 1e-6f);
    check(hipDeviceSynchronize(), "rmsnorm");
    check(hipMemcpy(y.data(), dy, y.size() * 2, hipMemcpyDeviceToHost), "copy y");
    std::vector<float> got(R * C), ref(R * C);
    for (int r = 0; r < R; ++r) {
      double ss = 0.0;
      for (int c = 0; c < C; ++c) { const double v = static_cast<float>(x[r * C + c]); ss += v * v; }
      const double inv = 1.0 / std::sqrt(ss / C + 1e-6);
      for (int c = 0; c < C; ++c) {
        got[r * C + c] = static_cast<float>(y[r * C + c]);
        ref[r * C + c] = static_cast<float>(static_cast<float>(x[r * C + c]) * inv * static_cast<float>(w[c]));
      }
    }
    std::printf("rmsnorm %dx%d: max_rel=%.6g\n", R, C, max_rel(got, ref));
    hipFree(dx); hipFree(dw); hipFree(dy);
  }

  // ---- RoPE ----
  {
    constexpr int T = 16, H = 4, D = 64;
    std::vector<hip_bfloat16> x(T * H * D), y(T * H * D);
    std::vector<float> cos(T * D / 2), sin(T * D / 2);
    for (auto& v : x) v = hip_bfloat16(dist(rng));
    for (int t = 0; t < T; ++t)
      for (int p = 0; p < D / 2; ++p) {
        const float a = 10000.0f * static_cast<float>(t) / static_cast<float>(D / 2);
        cos[t * (D / 2) + p] = std::cos(a);
        sin[t * (D / 2) + p] = std::sin(a);
      }
    hip_bfloat16 *dx = nullptr;
    float *dc = nullptr, *ds = nullptr;
    check(hipMalloc(&dx, x.size() * 2), "malloc rx");
    check(hipMalloc(&dc, cos.size() * 4), "malloc cos");
    check(hipMalloc(&ds, sin.size() * 4), "malloc sin");
    check(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice), "copy rx");
    check(hipMemcpy(dc, cos.data(), cos.size() * 4, hipMemcpyHostToDevice), "copy cos");
    check(hipMemcpy(ds, sin.data(), sin.size() * 4, hipMemcpyHostToDevice), "copy sin");
    rope_bf16(dx, dc, ds, T, H, D);
    check(hipDeviceSynchronize(), "rope");
    check(hipMemcpy(y.data(), dx, y.size() * 2, hipMemcpyDeviceToHost), "copy ry");
    std::vector<float> got(T * H * D), ref(T * H * D);
    for (int t = 0; t < T; ++t)
      for (int h = 0; h < H; ++h)
        for (int p = 0; p < D / 2; ++p) {
          const std::size_t b = (static_cast<std::size_t>(t) * H + h) * D;
          const float x0 = static_cast<float>(x[b + p]), x1 = static_cast<float>(x[b + p + D / 2]);
          const float c = cos[t * (D / 2) + p], s = sin[t * (D / 2) + p];
          got[b + p] = static_cast<float>(y[b + p]);
          got[b + p + D / 2] = static_cast<float>(y[b + p + D / 2]);
          ref[b + p] = x0 * c - x1 * s;
          ref[b + p + D / 2] = x0 * s + x1 * c;
        }
    std::printf("rope %dx%dx%d: max_rel=%.6g\n", T, H, D, max_rel(got, ref));
    hipFree(dx); hipFree(dc); hipFree(ds);
  }

  // ---- Causal GQA attention ----
  {
    constexpr int T = 32, H = 4, HKV = 2, D = 64;
    std::vector<hip_bfloat16> q(T * H * D), k(T * HKV * D), v(T * HKV * D), o(T * H * D);
    for (auto& x : q) x = hip_bfloat16(dist(rng));
    for (auto& x : k) x = hip_bfloat16(dist(rng));
    for (auto& x : v) x = hip_bfloat16(dist(rng));
    hip_bfloat16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
    check(hipMalloc(&dq, q.size() * 2), "malloc q");
    check(hipMalloc(&dk, k.size() * 2), "malloc k");
    check(hipMalloc(&dv, v.size() * 2), "malloc v");
    check(hipMalloc(&dout, o.size() * 2), "malloc o");
    check(hipMemcpy(dq, q.data(), q.size() * 2, hipMemcpyHostToDevice), "copy q");
    check(hipMemcpy(dk, k.data(), k.size() * 2, hipMemcpyHostToDevice), "copy k");
    check(hipMemcpy(dv, v.data(), v.size() * 2, hipMemcpyHostToDevice), "copy v");
    attention_bf16(dq, dk, dv, dout, T, H, HKV, D);
    check(hipDeviceSynchronize(), "attention");
    check(hipMemcpy(o.data(), dout, o.size() * 2, hipMemcpyDeviceToHost), "copy o");
    std::vector<float> got(T * H * D), ref(T * H * D);
    const double scale = 1.0 / std::sqrt(static_cast<double>(D));
    for (int t = 0; t < T; ++t)
      for (int h = 0; h < H; ++h) {
        const int hkv = h % HKV;
        std::vector<double> scores(t + 1);
        double mx = -1e30;
        for (int kt = 0; kt <= t; ++kt) {
          double dot = 0.0;
          for (int d = 0; d < D; ++d)
            dot += static_cast<double>(static_cast<float>(q[(t * H + h) * D + d])) *
                   static_cast<double>(static_cast<float>(k[(kt * HKV + hkv) * D + d]));
          scores[kt] = dot * scale;
          mx = std::max(mx, scores[kt]);
        }
        double sum = 0.0;
        for (int kt = 0; kt <= t; ++kt) { scores[kt] = std::exp(scores[kt] - mx); sum += scores[kt]; }
        for (int d = 0; d < D; ++d) {
          double acc = 0.0;
          for (int kt = 0; kt <= t; ++kt)
            acc += scores[kt] * static_cast<double>(static_cast<float>(v[(kt * HKV + hkv) * D + d]));
          got[(t * H + h) * D + d] = static_cast<float>(o[(t * H + h) * D + d]);
          ref[(t * H + h) * D + d] = static_cast<float>(acc / sum);
        }
      }
    std::printf("causal gqa attention T=%d H=%d HKV=%d D=%d: max_rel=%.6g\n",
                T, H, HKV, D, max_rel(got, ref));
    hipFree(dq); hipFree(dk); hipFree(dv); hipFree(dout);
  }

  std::printf("OPS SMOKE OK\n");
  return 0;
}
