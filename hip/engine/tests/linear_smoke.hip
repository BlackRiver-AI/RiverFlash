// RiverFlash HIP linear smoke tests: upstream tela::linear API on gfx1151.
#include "core/safetensors.h"
#include "kernels/linear/linear.h"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <random>
#include <string>
#include <vector>

using namespace tela;

static void check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP error in %s: %s\n", what, hipGetErrorString(e));
    std::exit(2);
  }
}

// ---- CPU ConvRot reference (matches upstream rotate_group16 + per-row scale) ----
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
static void convrot_quant_cpu(const std::vector<float>& x, int rows, int cols,
                              std::vector<std::int8_t>& codes, std::vector<float>& scale) {
  codes.resize(static_cast<std::size_t>(rows) * cols);
  scale.resize(rows);
  for (int r = 0; r < rows; ++r) {
    std::vector<float> all(cols);
    float peak = 0.0f;
    for (int g = 0; g < cols / 256; ++g) {
      float block[256]{}, transformed[256]{};
      for (int i = 0; i < 256; ++i) block[i] = x[static_cast<std::size_t>(r) * cols + g * 256 + i];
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

static void run_bf16_test() {
  constexpr int M = 32, N = 64, K = 128;
  std::mt19937 rng(11);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<__hip_bfloat16> hx(M * K), hw(N * K), hb(N);
  for (auto& v : hx) v = __hip_bfloat16(dist(rng));
  for (auto& v : hw) v = __hip_bfloat16(dist(rng));
  for (auto& v : hb) v = __hip_bfloat16(dist(rng));
  __hip_bfloat16 *dx = nullptr, *dw = nullptr, *db = nullptr, *dy = nullptr;
  check(hipMalloc(&dx, hx.size() * 2), "malloc x");
  check(hipMalloc(&dw, hw.size() * 2), "malloc w");
  check(hipMalloc(&db, hb.size() * 2), "malloc b");
  check(hipMalloc(&dy, M * N * 2), "malloc y");
  check(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice), "copy x");
  check(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice), "copy w");
  check(hipMemcpy(db, hb.data(), hb.size() * 2, hipMemcpyHostToDevice), "copy b");
  const linear::Coded coded = linear::quantize(linear::Format::bf16, linear::Path::base, linear::Input::plain,
                                               dx, M, K, nullptr, nullptr);
  linear::Weight w{};
  w.codes = dw; w.bias = db; w.rows = N; w.cols = K;
  linear::multiply(linear::Format::bf16, linear::Path::base, coded, w, dy, nullptr);
  check(hipDeviceSynchronize(), "bf16 linear");
  std::vector<__hip_bfloat16> hy(M * N);
  check(hipMemcpy(hy.data(), dy, hy.size() * 2, hipMemcpyDeviceToHost), "copy y");
  double max_rel = 0.0;
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      double acc = static_cast<float>(hb[n]);
      for (int k = 0; k < K; ++k)
        acc += static_cast<double>(static_cast<float>(hx[m * K + k])) *
               static_cast<double>(static_cast<float>(hw[n * K + k]));
      const double got = static_cast<float>(hy[m * N + n]);
      max_rel = std::max(max_rel, std::fabs(got - acc) / std::max(1e-3, std::fabs(acc)));
    }
  std::printf("bf16 linear %dx%dx%d+bias: max_rel=%.6g\n", M, N, K, max_rel);
  hipFree(dx); hipFree(dw); hipFree(db); hipFree(dy);
  if (max_rel > 2e-2) { std::fprintf(stderr, "bf16 linear FAILED\n"); std::exit(1); }
}

static void run_int8_test() {
  constexpr int M = 7, N = 16, K = 512;
  std::mt19937 rng(23);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<__hip_bfloat16> hx(M * K), hw(N * K);
  std::vector<float> fxk(M * K), fwk(N * K);
  for (int i = 0; i < M * K; ++i) { const float v = dist(rng); hx[i] = __hip_bfloat16(v); fxk[i] = static_cast<float>(hx[i]); }
  for (int i = 0; i < N * K; ++i) { const float v = dist(rng); hw[i] = __hip_bfloat16(v); fwk[i] = static_cast<float>(hw[i]); }
  std::vector<std::int8_t> xc_cpu, wc_cpu;
  std::vector<float> xs_cpu, ws_cpu;
  convrot_quant_cpu(fxk, M, K, xc_cpu, xs_cpu);
  convrot_quant_cpu(fwk, N, K, wc_cpu, ws_cpu);

  __hip_bfloat16 *dx = nullptr, *dw = nullptr, *dy = nullptr;
  std::int8_t *dwc = nullptr; float* dws = nullptr;
  check(hipMalloc(&dx, hx.size() * 2), "malloc x");
  check(hipMalloc(&dw, hw.size() * 2), "malloc w");
  check(hipMalloc(&dwc, N * K), "malloc wc");
  check(hipMalloc(&dws, N * 4), "malloc ws");
  check(hipMalloc(&dy, M * N * 2), "malloc y");
  check(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice), "copy x");
  check(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice), "copy w");

  linear::Weight w{};
  w.codes = dwc; w.scale = dws; w.rows = N; w.cols = K; w.group_size = 0;
  linear::int8::quantize_weight_bf16(dw, std::nullopt, w, nullptr);

  const std::size_t coded_bytes = linear::coded_bytes(linear::Format::int8, linear::Input::plain, M, K);
  void* d_coded = nullptr;
  check(hipMalloc(&d_coded, coded_bytes), "malloc coded");
  const linear::Coded xc = linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain, dx,
                                            M, K, d_coded, nullptr, &w);
  linear::multiply(linear::Format::int8, linear::Path::base, xc, w, dy, nullptr);
  check(hipDeviceSynchronize(), "int8 linear");

  std::vector<std::int8_t> xc_gpu(M * K), wc_gpu(N * K);
  std::vector<float> xs_gpu(M), ws_gpu(N);
  check(hipMemcpy(xc_gpu.data(), xc.codes, M * K, hipMemcpyDeviceToHost), "copy xc");
  check(hipMemcpy(xs_gpu.data(), xc.scale, M * 4, hipMemcpyDeviceToHost), "copy xs");
  check(hipMemcpy(wc_gpu.data(), w.codes, N * K, hipMemcpyDeviceToHost), "copy wc");
  check(hipMemcpy(ws_gpu.data(), w.scale, N * 4, hipMemcpyDeviceToHost), "copy ws");
  int xdiff = 0, wdiff = 0;
  for (std::size_t i = 0; i < xc_gpu.size(); ++i) xdiff = std::max(xdiff, std::abs(int(xc_gpu[i]) - int(xc_cpu[i])));
  for (std::size_t i = 0; i < wc_gpu.size(); ++i) wdiff = std::max(wdiff, std::abs(int(wc_gpu[i]) - int(wc_cpu[i])));
  double srel = 0.0;
  for (int i = 0; i < M; ++i) srel = std::max(srel, std::fabs(double(xs_gpu[i] - xs_cpu[i])) / std::max(1e-9, double(xs_cpu[i])));
  for (int i = 0; i < N; ++i) srel = std::max(srel, std::fabs(double(ws_gpu[i] - ws_cpu[i])) / std::max(1e-9, double(ws_cpu[i])));
  std::vector<__hip_bfloat16> hy(M * N);
  check(hipMemcpy(hy.data(), dy, hy.size() * 2, hipMemcpyDeviceToHost), "copy y");
  double max_rel = 0.0;
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      std::int32_t dot = 0;
      for (int k = 0; k < K; ++k) dot += std::int32_t(xc_cpu[m * K + k]) * std::int32_t(wc_cpu[n * K + k]);
      const float ref = static_cast<float>(dot) * xs_cpu[m] * ws_cpu[n];
      const double got = static_cast<float>(hy[m * N + n]);
      max_rel = std::max(max_rel, std::fabs(got - ref) / std::max(1e-3, std::fabs(double(ref))));
    }
  std::printf("int8 ConvRot linear %dx%dx%d: x_code_diff=%d w_code_diff=%d scale_rel=%.3g out_rel=%.6g\n",
              M, N, K, xdiff, wdiff, srel, max_rel);
  hipFree(dx); hipFree(dw); hipFree(dwc); hipFree(dws); hipFree(dy); hipFree(d_coded);
  if (xdiff || wdiff || srel > 1e-5 || max_rel > 2e-2) { std::fprintf(stderr, "int8 linear FAILED\n"); std::exit(1); }
}

static void run_real_checkpoint_test(const char* path) {
  tela::Safetensors st(path);
  const std::string wk = "blocks.0.attn.qkv_proj.weight";
  const std::string sk = "blocks.0.attn.qkv_proj.weight_scale";
  if (!st.has(wk) || !st.has(sk)) {
    std::printf("real checkpoint: %s / %s not found; skipping\n", wk.c_str(), sk.c_str());
    return;
  }
  const auto& wv = st.at(wk);
  const auto& sv = st.at(sk);
  if (wv.dtype != tela::Dtype::i8 || wv.shape.size() != 2 || sv.dtype != tela::Dtype::f32) {
    std::printf("real checkpoint: unexpected dtype/shape; skipping\n");
    return;
  }
  const int N = static_cast<int>(wv.shape[0]), K = static_cast<int>(wv.shape[1]);
  constexpr int M = 1, ROWS = 8;
  std::printf("real H3 checkpoint tensor: %s int8 [%d,%d], scale [%lld]\n", wk.c_str(), N, K, (long long)sv.shape[0]);

  std::mt19937 rng(31);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<__hip_bfloat16> hx(M * K);
  for (auto& v : hx) v = __hip_bfloat16(dist(rng));
  __hip_bfloat16* dx = nullptr; __hip_bfloat16* dy = nullptr;
  std::int8_t* dwc = nullptr; float* dws = nullptr;
  void* d_coded = nullptr;
  check(hipMalloc(&dx, hx.size() * 2), "malloc x");
  check(hipMalloc(&dwc, std::size_t(N) * K), "malloc wc");
  check(hipMalloc(&dws, std::size_t(N) * 4), "malloc ws");
  check(hipMalloc(&dy, std::size_t(M) * N * 2), "malloc y");
  check(hipMalloc(&d_coded, linear::coded_bytes(linear::Format::int8, linear::Input::plain, M, K)), "malloc coded");
  check(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice), "copy x");
  check(hipMemcpy(dwc, wv.data, std::size_t(N) * K, hipMemcpyHostToDevice), "copy wc");
  check(hipMemcpy(dws, sv.data, std::size_t(N) * 4, hipMemcpyHostToDevice), "copy ws");

  linear::Weight w{};
  w.codes = dwc; w.scale = dws; w.rows = N; w.cols = K; w.group_size = 0;
  const linear::Coded xc = linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain, dx,
                                            M, K, d_coded, nullptr, &w);
  linear::multiply(linear::Format::int8, linear::Path::base, xc, w, dy, nullptr);
  check(hipDeviceSynchronize(), "real checkpoint linear");

  std::vector<std::int8_t> xc_h(K); std::vector<float> xs_h(M);
  check(hipMemcpy(xc_h.data(), xc.codes, K, hipMemcpyDeviceToHost), "copy xc");
  check(hipMemcpy(xs_h.data(), xc.scale, 4, hipMemcpyDeviceToHost), "copy xs");
  std::vector<__hip_bfloat16> hy(ROWS);
  check(hipMemcpy(hy.data(), dy, ROWS * 2, hipMemcpyDeviceToHost), "copy y");
  const int8_t* w_host = reinterpret_cast<const int8_t*>(wv.data);
  const float* s_host = reinterpret_cast<const float*>(sv.data);
  double max_rel = 0.0;
  for (int n = 0; n < ROWS; ++n) {
    std::int64_t dot = 0;
    for (int k = 0; k < K; ++k) dot += std::int64_t(xc_h[k]) * std::int64_t(w_host[std::size_t(n) * K + k]);
    const float ref = static_cast<float>(dot) * xs_h[0] * s_host[n];
    const double got = static_cast<float>(hy[n]);
    max_rel = std::max(max_rel, std::fabs(got - ref) / std::max(1e-3, std::fabs(double(ref))));
  }
  std::printf("real H3 qkv_proj linear M=1, first %d rows: max_rel=%.6g\n", ROWS, max_rel);
  hipFree(dx); hipFree(dwc); hipFree(dws); hipFree(dy); hipFree(d_coded);
  if (max_rel > 3e-2) { std::fprintf(stderr, "real checkpoint linear FAILED\n"); std::exit(1); }
}

int main(int argc, char** argv) {
  hipDeviceProp_t prop{};
  check(hipGetDeviceProperties(&prop, 0), "props");
  std::printf("device: %s | arch: %s\n", prop.name, prop.gcnArchName);
  run_bf16_test();
  run_int8_test();
  const char* ckpt = argc > 1 ? argv[1] : std::getenv("RIVERFLASH_CHECKPOINT");
  if (ckpt && *ckpt) run_real_checkpoint_test(ckpt);
  else std::printf("real checkpoint test skipped (pass path or RIVERFLASH_CHECKPOINT)\n");
  std::printf("LINEAR SMOKE OK\n");
  return 0;
}
