// Numerical smoke test for the gfx1151 INT8 ConvRot quantizer + rowwise WMMA GEMM.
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

static void wht1(float v[16]) {
  for (int d2 = 0; d2 < 4; ++d2) {
    const float a0 = v[d2], a1 = v[d2 + 4], a2 = v[d2 + 8], a3 = v[d2 + 12];
    const float s = (a0 + a1) + (a2 + a3);
    v[d2] = s - 2.f * a3; v[d2 + 4] = s - 2.f * a2; v[d2 + 8] = s - 2.f * a1; v[d2 + 12] = s - 2.f * a0;
  }
  for (int q = 0; q < 16; q += 4) {
    const float a0 = v[q], a1 = v[q + 1], a2 = v[q + 2], a3 = v[q + 3];
    const float s = (a0 + a2) + (a1 + a3);
    v[q] = s - 2.f * a3; v[q + 1] = s - 2.f * a2; v[q + 2] = s - 2.f * a1; v[q + 3] = s - 2.f * a0;
  }
}

static void wht2(float v[16]) {
  for (int d0 = 0; d0 < 4; ++d0) {
    const float a0 = v[d0], a1 = v[d0 + 4], a2 = v[d0 + 8], a3 = v[d0 + 12];
    const float s = (a0 + a1) + (a2 + a3);
    v[d0] = s - 2.f * a3; v[d0 + 4] = s - 2.f * a2; v[d0 + 8] = s - 2.f * a1; v[d0 + 12] = s - 2.f * a0;
  }
  for (int q = 0; q < 16; q += 4) {
    const float a0 = v[q], a1 = v[q + 1], a2 = v[q + 2], a3 = v[q + 3];
    const float s = (a0 + a1) + (a2 + a3);
    v[q] = (s - 2.f * a3) * 0.0625f; v[q + 1] = (s - 2.f * a2) * 0.0625f;
    v[q + 2] = (s - 2.f * a1) * 0.0625f; v[q + 3] = (s - 2.f * a0) * 0.0625f;
  }
}

// Simulates all 16 half-warp lanes together, matching rotate_group16's shared-memory
// transposes and two 16-point WHT passes.
static void convrot_block_cpu(const float in[256], float out[256]) {
  float a[16][16], b[16][16];
  for (int t = 0; t < 16; ++t)
    for (int r = 0; r < 16; ++r) a[t][r] = in[r * 16 + t];
  for (int t = 0; t < 16; ++t) wht1(a[t]);
  for (int t = 0; t < 16; ++t)
    for (int r = 0; r < 16; ++r) b[t][r] = a[r][t];
  for (int t = 0; t < 16; ++t) wht2(b[t]);
  for (int t = 0; t < 16; ++t)
    for (int r = 0; r < 16; ++r) out[t * 16 + r] = b[t][r];
}

static void quant_cpu(const std::vector<hip_bfloat16>& x, int rows, int cols,
                      std::vector<std::int8_t>& codes, std::vector<float>& scale) {
  codes.resize(static_cast<std::size_t>(rows) * cols);
  scale.resize(rows);
  std::vector<float> sm(272);
  for (int r = 0; r < rows; ++r) {
    std::vector<float> all(cols);
    float peak = 0.0f;
    for (int g = 0; g < cols / 256; ++g) {
      float block[256]{}, transformed[256]{};
      for (int i = 0; i < 256; ++i)
        block[i] = static_cast<float>(x[static_cast<std::size_t>(r) * cols + g * 256 + i]);
      convrot_block_cpu(block, transformed);
      for (int i = 0; i < 256; ++i) {
        all[g * 256 + i] = transformed[i];
        peak = std::max(peak, std::fabs(transformed[i]));
      }
    }
    const float top = std::max(peak, 1e-30f);
    const float inv = 127.0f / top;
    scale[r] = top / 127.0f;
    for (int i = 0; i < cols; ++i) {
      int q = static_cast<int>(std::nearbyint(all[i] * inv));
      q = std::clamp(q, -127, 127);
      codes[static_cast<std::size_t>(r) * cols + i] = static_cast<std::int8_t>(q);
    }
  }
}

int main() {
  constexpr int M = 8, K = 512, N = 16;
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<hip_bfloat16> x(M * K), w(N * K);
  for (auto& v : x) v = hip_bfloat16(dist(rng));
  for (auto& v : w) v = hip_bfloat16(dist(rng));

  std::vector<std::int8_t> xc_cpu, wc_cpu;
  std::vector<float> xs_cpu, ws_cpu;
  quant_cpu(x, M, K, xc_cpu, xs_cpu);
  quant_cpu(w, N, K, wc_cpu, ws_cpu);

  hip_bfloat16 *dx = nullptr, *dw = nullptr, *dc = nullptr;
  std::int8_t *dxc = nullptr, *dwc = nullptr;
  float *dxs = nullptr, *dws = nullptr;
  check(hipMalloc(&dx, x.size() * 2), "malloc x");
  check(hipMalloc(&dw, w.size() * 2), "malloc w");
  check(hipMalloc(&dxc, M * K), "malloc xc");
  check(hipMalloc(&dwc, N * K), "malloc wc");
  check(hipMalloc(&dxs, M * 4), "malloc xs");
  check(hipMalloc(&dws, N * 4), "malloc ws");
  check(hipMalloc(&dc, M * N * 2), "malloc c");
  check(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice), "copy x");
  check(hipMemcpy(dw, w.data(), w.size() * 2, hipMemcpyHostToDevice), "copy w");
  convrot_quantize_bf16(dx, dxc, dxs, M, K);
  convrot_quantize_bf16(dw, dwc, dws, N, K);
  check(hipDeviceSynchronize(), "quantize");
  std::vector<std::int8_t> xc(M * K), wc(N * K);
  std::vector<float> xs(M), ws(N);
  check(hipMemcpy(xc.data(), dxc, M * K, hipMemcpyDeviceToHost), "copy xc");
  check(hipMemcpy(wc.data(), dwc, N * K, hipMemcpyDeviceToHost), "copy wc");
  check(hipMemcpy(xs.data(), dxs, M * 4, hipMemcpyDeviceToHost), "copy xs");
  check(hipMemcpy(ws.data(), dws, N * 4, hipMemcpyDeviceToHost), "copy ws");

  int code_diff = 0;
  for (std::size_t i = 0; i < xc.size(); ++i) code_diff = std::max(code_diff, std::abs(int(xc[i]) - int(xc_cpu[i])));
  for (std::size_t i = 0; i < wc.size(); ++i) code_diff = std::max(code_diff, std::abs(int(wc[i]) - int(wc_cpu[i])));
  double scale_rel = 0.0;
  for (int i = 0; i < M; ++i) scale_rel = std::max(scale_rel, std::fabs(double(xs[i] - xs_cpu[i])) / std::max(1e-9, double(xs_cpu[i])));
  for (int i = 0; i < N; ++i) scale_rel = std::max(scale_rel, std::fabs(double(ws[i] - ws_cpu[i])) / std::max(1e-9, double(ws_cpu[i])));
  std::printf("convrot quantize: max_code_diff=%d max_scale_rel=%.6g\n", code_diff, scale_rel);


  i8_rowwise_gemm(dxc, dxs, dwc, dws, dc, M, N, K);
  check(hipDeviceSynchronize(), "gemm");
  std::vector<hip_bfloat16> c(M * N);
  check(hipMemcpy(c.data(), dc, c.size() * 2, hipMemcpyDeviceToHost), "copy c");
  double max_rel = 0.0;
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      std::int32_t dot = 0;
      for (int k = 0; k < K; ++k)
        dot += std::int32_t(xc_cpu[m * K + k]) * std::int32_t(wc_cpu[n * K + k]);
      const float ref = static_cast<float>(dot) * xs_cpu[m] * ws_cpu[n];
      const float got = static_cast<float>(c[m * N + n]);
      max_rel = std::max(max_rel, std::fabs(double(got - ref)) / std::max(1e-3, std::fabs(double(ref))));
    }
  std::printf("int8 rowwise gemm %dx%dx%d: max_rel=%.6g\n", M, N, K, max_rel);
  const bool ok = code_diff == 0 && scale_rel < 1e-5 && max_rel < 2e-2;
  std::printf(ok ? "CONVROT SMOKE OK\n" : "CONVROT SMOKE FAILED\n");
  return ok ? 0 : 1;
}
