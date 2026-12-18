// gfx1151 INT8 GEMM on native AMD WMMA (rocWMMA int8 16x16x32 fragments)
// with one scale per activation row and one per weight row, bf16 output.
#include "backend.h"

#include <rocwmma.hpp>

namespace riverflash::hip {
namespace {

using namespace rocwmma;

__global__ void i8_rowwise_kernel(const std::int8_t* __restrict__ a, const float* __restrict__ a_scale,
                                  const std::int8_t* __restrict__ b, const float* __restrict__ b_scale,
                                  hip_bfloat16* __restrict__ c, int m, int n, int k,
                                  const hip_bfloat16* __restrict__ bias) {
  __shared__ std::int32_t tiles[4][256];
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp_m = (warp >> 1) * 16;
  const int warp_n = (warp & 1) * 16;
  const int block_m = static_cast<int>(blockIdx.y) * 32;
  const int block_n = static_cast<int>(blockIdx.x) * 32;

  fragment<matrix_a, 16, 16, 32, std::int8_t, row_major> fa;
  fragment<matrix_b, 16, 16, 32, std::int8_t, col_major> fb;
  fragment<accumulator, 16, 16, 32, std::int32_t> fc;
  fill_fragment(fc, 0);

  for (int kk = 0; kk < k; kk += 32) {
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
      float v = static_cast<float>(tiles[warp][idx]) * a_scale[row] * b_scale[out_col];
      if (bias) v += static_cast<float>(bias[out_col]);
      c[static_cast<std::size_t>(row) * n + out_col] = hip_bfloat16(v);
    }
  }
}

}  // namespace

void i8_rowwise_gemm(const std::int8_t* a, const float* a_scale,
                     const std::int8_t* b, const float* b_scale,
                     hip_bfloat16* c, int m, int n, int k,
                     hipStream_t stream, const hip_bfloat16* bias) {
  const dim3 block(128);
  const dim3 grid((n + 31) / 32, (m + 31) / 32);
  i8_rowwise_kernel<<<grid, block, 0, stream>>>(a, a_scale, b, b_scale, c, m, n, k, bias);
}

}  // namespace riverflash::hip
