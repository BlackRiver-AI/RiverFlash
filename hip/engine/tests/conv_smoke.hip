// Numerical check of the HIP conv3d path (im2col + hipBLAS + epilogue) for
// FP16 and INT8 ConvRot against CPU references.
#include "kernels/conv/conv.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace tela::conv;

static void check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP error in %s: %s\n", what, hipGetErrorString(e));
    std::exit(2);
  }
}

int main() {
  constexpr int N = 1, D = 1, H = 5, W = 5, C = 8, K = 16, T = 1, R = 3, S = 3;
  constexpr int OH = H - R + 1, OW = W - S + 1;
  std::mt19937 rng(5);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  std::vector<__half> x(std::size_t(N) * D * H * W * C);
  std::vector<__half> w_src(std::size_t(K) * C * T * R * S);
  std::vector<__half> bias(K);
  for (auto& v : x) v = __float2half_rn(dist(rng));
  for (auto& v : w_src) v = __float2half_rn(dist(rng));
  for (auto& v : bias) v = __float2half_rn(dist(rng));
  std::vector<__half> residual(std::size_t(N) * OH * OW * K);
  for (auto& v : residual) v = __float2half_rn(0.5f * dist(rng));

  __half *dx = nullptr, *dw_src = nullptr, *dbias = nullptr, *dres = nullptr, *dout = nullptr, *dmem = nullptr;
  const Shape in_shape{N, D, H, W, C};
  const std::size_t in_bytes = std::size_t(N) * D * H * W * C * sizeof(__half);
  check(hipMalloc(&dx, in_bytes), "dx");
  check(hipMalloc(&dw_src, w_src.size() * 2), "dw");
  check(hipMalloc(&dbias, K * 2), "db");
  check(hipMalloc(&dres, residual.size() * 2), "dres");
  check(hipMalloc(&dout, std::size_t(N) * OH * OW * K * 2), "dout");
  check(hipMemcpy(dx, x.data(), in_bytes, hipMemcpyHostToDevice), "cp x");
  check(hipMemcpy(dw_src, w_src.data(), w_src.size() * 2, hipMemcpyHostToDevice), "cp w");
  check(hipMemcpy(dbias, bias.data(), K * 2, hipMemcpyHostToDevice), "cp b");
  check(hipMemcpy(dres, residual.data(), residual.size() * 2, hipMemcpyHostToDevice), "cp r");

  // ---- FP16 convolve ----
  {
    const std::size_t wb = weight_bytes(Format::fp16, K, T, R, S, C);
    check(hipMalloc(&dmem, wb), "wmem");
    const Weight w = weight_at(Format::fp16, dmem, K, T, R, S, C);
    prepare_weight(Format::fp16, dw_src, dbias, K, C, T, R, S, 0, w, nullptr);
    Input in{.codes = dx, .scale = nullptr, .shape = in_shape};
    convolve(Path::base, Format::fp16, in, w, 1, 1, dres, dout, nullptr);
    check(hipDeviceSynchronize(), "sync fp16");
    std::vector<__half> out(std::size_t(N) * OH * OW * K);
    check(hipMemcpy(out.data(), dout, out.size() * 2, hipMemcpyDeviceToHost), "cp out");

    double max_abs = 0.0;
    for (int oy = 0; oy < OH; ++oy)
      for (int ox = 0; ox < OW; ++ox)
        for (int k = 0; k < K; ++k) {
          double acc = 0.0;
          for (int r = 0; r < R; ++r)
            for (int s = 0; s < S; ++s)
              for (int c = 0; c < C; ++c) {
                const double xv = __half2float(x[(((oy + r) * W + (ox + s)) * C) + c]);
                const double wv = __half2float(w_src[(((k * C + c) * T) * R + r) * S + s]);
                acc += xv * wv;
              }
          const std::size_t oi = (std::size_t(oy) * OW + ox) * K + k;
          acc += __half2float(bias[k]) + __half2float(residual[oi]);
          const double ref = std::min(std::max(acc, -65504.0), 65504.0);
          max_abs = std::max(max_abs, std::fabs(__half2float(out[oi]) - ref));
        }
    std::printf("conv fp16 5x5x8 -> 3x3x16: max_abs=%.6g\n", max_abs);
    hipFree(dmem);
    dmem = nullptr;
    if (max_abs > 2e-2) { std::fprintf(stderr, "conv fp16 FAILED\n"); return 1; }
  }

  // ---- INT8 ConvRot prepare + convolve (requires a power-of-two channel count >= 16) ----
  constexpr int C8 = 16;
  {
    std::vector<__half> x8(std::size_t(N) * D * H * W * C8);
    for (auto& v : x8) v = __float2half_rn(dist(rng));
    std::vector<__half> w8(std::size_t(K) * C8 * T * R * S);
    for (auto& v : w8) v = __float2half_rn(dist(rng));
    __half *dx8 = nullptr, *dw8 = nullptr, *dout8 = nullptr;
    check(hipMalloc(&dx8, x8.size() * 2), "dx8");
    check(hipMalloc(&dw8, w8.size() * 2), "dw8");
    check(hipMalloc(&dout8, std::size_t(N) * OH * OW * K * 2), "dout8");
    check(hipMemcpy(dx8, x8.data(), x8.size() * 2, hipMemcpyHostToDevice), "cp x8");
    check(hipMemcpy(dw8, w8.data(), w8.size() * 2, hipMemcpyHostToDevice), "cp w8");

    const Shape shape8{N, D, H, W, C8};
    const std::size_t prep_bytes = prepared_bytes(Format::int8_rot, shape8, Pad{}, C8);
    void* dprep = nullptr;
    check(hipMalloc(&dprep, prep_bytes), "dprep");
    const Input in = prepare(Path::fast, Format::int8_rot, dx8, shape8, nullptr, nullptr, nullptr, 0, Pad{}, C8,
                             dprep, nullptr);
    const std::size_t wb = weight_bytes(Format::int8_rot, K, T, R, S, C8);
    check(hipMalloc(&dmem, wb), "wmem8");
    const Weight w = weight_at(Format::int8_rot, dmem, K, T, R, S, C8);
    prepare_weight(Format::int8_rot, dw8, dbias, K, C8, T, R, S, 0, w, nullptr);
    convolve(Path::base, Format::int8_rot, in, w, 1, 1, nullptr, dout8, nullptr);
    check(hipDeviceSynchronize(), "sync int8");

    // CPU reference over prepared quantised codes and scales.
    std::vector<std::int8_t> xc(std::size_t(N) * D * H * W * C8);
    std::vector<float> xs(N);
    std::vector<std::int8_t> wc(std::size_t(K) * T * R * S * C8);
    std::vector<float> ws(K), wb_bias(K);
    std::vector<__half> out(std::size_t(N) * OH * OW * K);
    check(hipMemcpy(xc.data(), in.codes, xc.size(), hipMemcpyDeviceToHost), "cp xc");
    check(hipMemcpy(xs.data(), in.scale, xs.size() * sizeof(float), hipMemcpyDeviceToHost), "cp xs");
    check(hipMemcpy(wc.data(), w.codes, wc.size(), hipMemcpyDeviceToHost), "cp wc");
    check(hipMemcpy(ws.data(), w.scale, ws.size() * sizeof(float), hipMemcpyDeviceToHost), "cp ws");
    check(hipMemcpy(wb_bias.data(), w.bias, wb_bias.size() * sizeof(float), hipMemcpyDeviceToHost), "cp wbias");
    check(hipMemcpy(out.data(), dout8, out.size() * 2, hipMemcpyDeviceToHost), "cp out8");
    double max_abs = 0.0;
    for (int oy = 0; oy < OH; ++oy)
      for (int ox = 0; ox < OW; ++ox)
        for (int k = 0; k < K; ++k) {
          std::int64_t acc = 0;
          for (int r = 0; r < R; ++r)
            for (int s = 0; s < S; ++s)
              for (int c = 0; c < C8; ++c) {
                const int xv = xc[(((oy + r) * W + (ox + s)) * C8) + c];
                const int wv = wc[(((k * T + (0)) * R + r) * S + s) * C8 + c];
                acc += std::int64_t(xv) * std::int64_t(wv);
              }
          const float ref = float(acc) * xs[0] * ws[k] + wb_bias[k];
          const std::size_t oi = (std::size_t(oy) * OW + ox) * K + k;
          max_abs = std::max(max_abs, std::fabs(__half2float(out[oi]) - double(ref)));
        }
    std::printf("conv int8_rot 5x5x16 -> 3x3x16: max_abs=%.6g\n", max_abs);
    hipFree(dprep); hipFree(dout8); hipFree(dx8); hipFree(dw8);
    if (max_abs > 2e-2) { std::fprintf(stderr, "conv int8 FAILED\n"); return 1; }
  }
  hipFree(dmem); hipFree(dx); hipFree(dw_src); hipFree(dbias); hipFree(dres); hipFree(dout);
  std::printf("CONV SMOKE OK\n");
  return 0;
}
