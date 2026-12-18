// Numerical smoke test for the RiverFlash gfx1151 HIP backend.
#include "backend.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using riverflash::hip::bf16_gemm;
using riverflash::hip::i8_groupwise_gemm;
using riverflash::hip::bf16_gemm_nt;

static void check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP error in %s: %s\n", what, hipGetErrorString(e));
    std::exit(2);
  }
}

int main() {
  hipDeviceProp_t prop{};
  check(hipGetDeviceProperties(&prop, 0), "hipGetDeviceProperties");
  std::printf("device: %s | arch: %s | CUs: %d | warp: %d | mem: %.1f GiB\n",
              prop.name, prop.gcnArchName, prop.multiProcessorCount, prop.warpSize,
              static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

  constexpr int M = 128, N = 128, K = 128, G = 64;
  std::mt19937 rng(1234);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<hip_bfloat16> ha(M * K), hb(K * N);
  for (auto& v : ha) v = hip_bfloat16(dist(rng));
  for (auto& v : hb) v = hip_bfloat16(dist(rng));

  std::vector<float> hc(M * N, 0.0f), ref(M * N, 0.0f);
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      double acc = 0.0;
      for (int k = 0; k < K; ++k) acc += static_cast<double>(static_cast<float>(ha[m * K + k])) *
                                       static_cast<double>(static_cast<float>(hb[k * N + n]));
      ref[m * N + n] = static_cast<float>(acc);
    }

  hip_bfloat16 *da = nullptr, *db = nullptr;
  float* dc = nullptr;
  check(hipMalloc(&da, ha.size() * sizeof(hip_bfloat16)), "hipMalloc a");
  check(hipMalloc(&db, hb.size() * sizeof(hip_bfloat16)), "hipMalloc b");
  check(hipMalloc(&dc, hc.size() * sizeof(float)), "hipMalloc c");
  check(hipMemcpy(da, ha.data(), ha.size() * sizeof(hip_bfloat16), hipMemcpyHostToDevice), "copy a");
  check(hipMemcpy(db, hb.data(), hb.size() * sizeof(hip_bfloat16), hipMemcpyHostToDevice), "copy b");
  bf16_gemm(da, db, dc, M, N, K);
  check(hipDeviceSynchronize(), "bf16 gemm");
  check(hipMemcpy(hc.data(), dc, hc.size() * sizeof(float), hipMemcpyDeviceToHost), "copy c");

  double max_abs = 0.0, max_rel = 0.0;
  for (std::size_t i = 0; i < hc.size(); ++i) {
    const double a = std::fabs(hc[i] - ref[i]);
    max_abs = std::max(max_abs, a);
    max_rel = std::max(max_rel, a / std::max(1e-9, static_cast<double>(std::fabs(ref[i]))));
  }
  std::printf("bf16 gemm %dx%dx%d: max_abs=%.6g max_rel=%.6g\n", M, N, K, max_abs, max_rel);
  const bool bf16_ok = max_rel < 2e-2 || max_abs < 1e-2;

  // Weight-layout GEMM with bias: B is stored [N,K].
  std::vector<hip_bfloat16> hw(N * K), hbias(N), hnt(M * N), nt_ref(M * N);
  for (auto& v : hw) v = hip_bfloat16(dist(rng));
  for (auto& v : hbias) v = hip_bfloat16(dist(rng));
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      double acc = static_cast<float>(hbias[n]);
      for (int k = 0; k < K; ++k) acc += static_cast<double>(static_cast<float>(ha[m * K + k])) *
                                       static_cast<double>(static_cast<float>(hw[n * K + k]));
      nt_ref[m * N + n] = static_cast<float>(acc);
    }
  hip_bfloat16 *dw = nullptr, *dbias = nullptr, *dnt = nullptr;
  check(hipMalloc(&dw, hw.size() * 2), "malloc w");
  check(hipMalloc(&dbias, hbias.size() * 2), "malloc bias");
  check(hipMalloc(&dnt, hnt.size() * 2), "malloc nt");
  check(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice), "copy w");
  check(hipMemcpy(dbias, hbias.data(), hbias.size() * 2, hipMemcpyHostToDevice), "copy bias");
  bf16_gemm_nt(da, dw, dbias, dnt, M, N, K);
  check(hipDeviceSynchronize(), "bf16 gemm nt");
  check(hipMemcpy(hnt.data(), dnt, hnt.size() * 2, hipMemcpyDeviceToHost), "copy nt");
  double nt_abs = 0.0, nt_rel = 0.0;
  for (std::size_t i = 0; i < hnt.size(); ++i) {
    const double a = std::fabs(static_cast<double>(static_cast<float>(hnt[i])) - nt_ref[i]);
    nt_abs = std::max(nt_abs, a);
    nt_rel = std::max(nt_rel, a / std::max(1e-9, static_cast<double>(std::fabs(nt_ref[i]))));
  }
  std::printf("bf16 gemm_nt+bias %dx%dx%d: max_abs=%.6g max_rel=%.6g\n", M, N, K, nt_abs, nt_rel);
  const bool nt_ok = nt_rel < 2e-2 || nt_abs < 1e-2;
  check(hipFree(dw), "free w"); check(hipFree(dbias), "free bias"); check(hipFree(dnt), "free nt");

  // Groupwise INT8 reference and kernel.
  std::vector<std::int8_t> qa(M * K), qb(N * K);
  std::vector<float> sa(M * (K / G)), sb(N * (K / G));
  for (int m = 0; m < M; ++m)
    for (int g = 0; g < K / G; ++g) {
      float amax = 0.0f;
      for (int t = 0; t < G; ++t) amax = std::max(amax, std::fabs(static_cast<float>(ha[m * K + g * G + t])));
      const float scale = std::max(amax, 1e-6f) / 127.0f;
      sa[m * (K / G) + g] = scale;
      for (int t = 0; t < G; ++t) {
        const float q = std::nearbyint(static_cast<float>(ha[m * K + g * G + t]) / scale);
        qa[m * K + g * G + t] = static_cast<std::int8_t>(std::clamp(q, -127.0f, 127.0f));
      }
    }
  // B is consumed as [N,K]: transpose the KxN bf16 tile.
  for (int n = 0; n < N; ++n)
    for (int g = 0; g < K / G; ++g) {
      float amax = 0.0f;
      for (int t = 0; t < G; ++t) amax = std::max(amax, std::fabs(static_cast<float>(hb[(g * G + t) * N + n])));
      const float scale = std::max(amax, 1e-6f) / 127.0f;
      sb[n * (K / G) + g] = scale;
      for (int t = 0; t < G; ++t) {
        const float q = std::nearbyint(static_cast<float>(hb[(g * G + t) * N + n]) / scale);
        qb[n * K + g * G + t] = static_cast<std::int8_t>(std::clamp(q, -127.0f, 127.0f));
      }
    }

  std::vector<float> iref(M * N, 0.0f), iout(M * N, 0.0f);
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      double acc = 0.0;
      for (int g = 0; g < K / G; ++g) {
        std::int32_t dot = 0;
        for (int t = 0; t < G; ++t)
          dot += static_cast<std::int32_t>(qa[m * K + g * G + t]) * static_cast<std::int32_t>(qb[n * K + g * G + t]);
        acc += static_cast<double>(dot) * sa[m * (K / G) + g] * sb[n * (K / G) + g];
      }
      iref[m * N + n] = static_cast<float>(acc);
    }

  std::int8_t *dqa = nullptr, *dqb = nullptr;
  float *dsa = nullptr, *dsb = nullptr, *dic = nullptr;
  check(hipMalloc(&dqa, qa.size()), "hipMalloc qa");
  check(hipMalloc(&dqb, qb.size()), "hipMalloc qb");
  check(hipMalloc(&dsa, sa.size() * sizeof(float)), "hipMalloc sa");
  check(hipMalloc(&dsb, sb.size() * sizeof(float)), "hipMalloc sb");
  check(hipMalloc(&dic, iout.size() * sizeof(float)), "hipMalloc ic");
  check(hipMemcpy(dqa, qa.data(), qa.size(), hipMemcpyHostToDevice), "copy qa");
  check(hipMemcpy(dqb, qb.data(), qb.size(), hipMemcpyHostToDevice), "copy qb");
  check(hipMemcpy(dsa, sa.data(), sa.size() * sizeof(float), hipMemcpyHostToDevice), "copy sa");
  check(hipMemcpy(dsb, sb.data(), sb.size() * sizeof(float), hipMemcpyHostToDevice), "copy sb");
  i8_groupwise_gemm(dqa, dsa, dqb, dsb, dic, M, N, K, G);
  check(hipDeviceSynchronize(), "i8 gemm");
  check(hipMemcpy(iout.data(), dic, iout.size() * sizeof(float), hipMemcpyDeviceToHost), "copy ic");

  double i_abs = 0.0, i_rel = 0.0;
  for (std::size_t i = 0; i < iout.size(); ++i) {
    const double a = std::fabs(iout[i] - iref[i]);
    i_abs = std::max(i_abs, a);
    i_rel = std::max(i_rel, a / std::max(1e-9, static_cast<double>(std::fabs(iref[i]))));
  }
  std::printf("int8 groupwise gemm %dx%dx%d g=%d: max_abs=%.6g max_rel=%.6g\n", M, N, K, G, i_abs, i_rel);
  const bool i8_ok = i_rel < 1e-4 || i_abs < 1e-4;

  check(hipFree(da), "free a"); check(hipFree(db), "free b"); check(hipFree(dc), "free c");
  check(hipFree(dqa), "free qa"); check(hipFree(dqb), "free qb");
  check(hipFree(dsa), "free sa"); check(hipFree(dsb), "free sb"); check(hipFree(dic), "free ic");

  if (!bf16_ok || !nt_ok || !i8_ok) {
    std::fprintf(stderr, "SMOKE FAILED (bf16_ok=%d nt_ok=%d int8_ok=%d)\n", bf16_ok, nt_ok, i8_ok);
    return 1;
  }
  std::printf("SMOKE OK\n");
  return 0;
}
