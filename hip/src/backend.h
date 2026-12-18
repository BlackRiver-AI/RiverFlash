#pragma once
// RiverFlash HIP backend surface. This is the AMD path; it does not include or
// depend on CUDA. The upstream CUDA sources remain under native/ as reference.
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>

#include <cstdint>

namespace riverflash::hip {

// C[M,N] = A[M,K] * B[K,N], A row-major bf16, B row-major bf16, C f32.
// M and N should be multiples of 32, K a multiple of 16 for the fast path.
void bf16_gemm(const hip_bfloat16* a, const hip_bfloat16* b, float* c,
               int m, int n, int k, hipStream_t stream = nullptr);

// Groupwise INT8 GEMM with symmetric per-row/per-column group scales.
// A: int8 [M,K] row-major,  a_scale: f32 [M, K/group]
// B: int8 [N,K] row-major (transposed weights), b_scale: f32 [N, K/group]
// C: f32 [M,N]
void i8_groupwise_gemm(const std::int8_t* a, const float* a_scale,
                       const std::int8_t* b, const float* b_scale,
                       float* c, int m, int n, int k, int group,
                       hipStream_t stream = nullptr);

}  // namespace riverflash::hip
