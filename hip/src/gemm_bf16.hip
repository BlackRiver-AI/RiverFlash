// gfx1151 bf16 GEMM on native AMD WMMA via rocWMMA. Wave32, 16x16x16 fragments.
#include "backend.h"

#include <rocwmma.hpp>

namespace riverflash::hip {
namespace {

using namespace rocwmma;

// One block computes a 32x32 output tile with four wave32 warps (2x2 grid of
// 16x16 fragments). K advances in 16-element steps.
__global__ void bf16_gemm_kernel(const hip_bfloat16* __restrict__ a,
                                 const hip_bfloat16* __restrict__ b,
                                 float* __restrict__ c,
                                 int m, int n, int k) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int warp_m = (warp >> 1) * 16;
  const int warp_n = (warp & 1) * 16;
  const int block_m = static_cast<int>(blockIdx.y) * 32;
  const int block_n = static_cast<int>(blockIdx.x) * 32;

  fragment<matrix_a, 16, 16, 16, hip_bfloat16, row_major> fa;
  fragment<matrix_b, 16, 16, 16, hip_bfloat16, row_major> fb;
  fragment<accumulator, 16, 16, 16, float> fc;
  fill_fragment(fc, 0.0f);

  for (int kk = 0; kk < k; kk += 16) {
    load_matrix_sync(fa, a + static_cast<std::size_t>(block_m + warp_m) * k + kk, k);
    load_matrix_sync(fb, b + static_cast<std::size_t>(kk) * n + (block_n + warp_n), n);
    mma_sync(fc, fa, fb, fc);
  }

  store_matrix_sync(c + static_cast<std::size_t>(block_m + warp_m) * n + (block_n + warp_n),
                    fc, n, mem_row_major);
}

// Weight layout: B is [N,K] row-major, so the logical KxN tile is col_major.
template <bool Add>
__global__ void bf16_gemm_nt_kernel(const hip_bfloat16* __restrict__ a,
                                    const hip_bfloat16* __restrict__ b,
                                    const hip_bfloat16* __restrict__ bias,
                                    hip_bfloat16* __restrict__ c,
                                    int m, int n, int k) {
  __shared__ float tiles[4][256];
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp_m = (warp >> 1) * 16;
  const int warp_n = (warp & 1) * 16;
  const int block_m = static_cast<int>(blockIdx.y) * 32;
  const int block_n = static_cast<int>(blockIdx.x) * 32;

  fragment<matrix_a, 16, 16, 16, hip_bfloat16, row_major> fa;
  fragment<matrix_b, 16, 16, 16, hip_bfloat16, col_major> fb;
  fragment<accumulator, 16, 16, 16, float> fc;
  fill_fragment(fc, 0.0f);

  for (int kk = 0; kk < k; kk += 16) {
    load_matrix_sync(fa, a + static_cast<std::size_t>(block_m + warp_m) * k + kk, k);
    load_matrix_sync(fb, b + static_cast<std::size_t>(block_n + warp_n) * k + kk, k);
    mma_sync(fc, fa, fb, fc);
  }

  store_matrix_sync(tiles[warp], fc, 16, mem_row_major);
  __syncwarp(0xffffffffULL);
  for (int idx = lane; idx < 256; idx += 32) {
    const int r = idx >> 4, col = idx & 15;
    const int row = block_m + warp_m + r;
    const int out_col = block_n + warp_n + col;
    if (row < m && out_col < n) {
      float v = tiles[warp][idx] + (bias ? static_cast<float>(bias[out_col]) : 0.0f);
      if constexpr (Add) {
        const std::size_t at = static_cast<std::size_t>(row) * n + out_col;
        v += static_cast<float>(c[at]);
        c[at] = hip_bfloat16(v);
      } else {
        c[static_cast<std::size_t>(row) * n + out_col] = hip_bfloat16(v);
      }
    }
  }
}

}  // namespace

void bf16_gemm_nt(const hip_bfloat16* a, const hip_bfloat16* b, const hip_bfloat16* bias,
                  hip_bfloat16* c, int m, int n, int k, hipStream_t stream) {
  const dim3 block(128);
  const dim3 grid((n + 31) / 32, (m + 31) / 32);
  bf16_gemm_nt_kernel<false><<<grid, block, 0, stream>>>(a, b, bias, c, m, n, k);
}

void bf16_gemm_nt_add(const hip_bfloat16* a, const hip_bfloat16* b, const hip_bfloat16* bias,
                      hip_bfloat16* c, int m, int n, int k, hipStream_t stream) {
  const dim3 block(128);
  const dim3 grid((n + 31) / 32, (m + 31) / 32);
  bf16_gemm_nt_kernel<true><<<grid, block, 0, stream>>>(a, b, bias, c, m, n, k);
}

void bf16_gemm(const hip_bfloat16* a, const hip_bfloat16* b, float* c,
               int m, int n, int k, hipStream_t stream) {
  const dim3 block(128);
  const dim3 grid((n + 31) / 32, (m + 31) / 32);
  bf16_gemm_kernel<<<grid, block, 0, stream>>>(a, b, c, m, n, k);
}

}  // namespace riverflash::hip
