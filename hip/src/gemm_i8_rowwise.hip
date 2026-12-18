// gfx1151 INT8 GEMM on native AMD WMMA (rocWMMA int8 16x16x32 fragments)
// with one scale per activation row and one per weight row, bf16 output.
// Large H3 ConvRot shapes use a shared-memory tiled 128x128x64 kernel with
// supertile block swizzling for L2 reuse and fused dequant/bias epilogue;
// small/odd shapes keep the simple direct kernel.
#include "backend.h"

#include <rocwmma.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace riverflash::hip {
namespace {

using namespace rocwmma;

constexpr int kTileM = 128, kTileN = 128, kTileK = 64;
constexpr int kTileThreads = 256;
constexpr int kGroupM = 8;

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

struct __align__(16) TiledShared {
  union {
    struct {
      std::int8_t a[kTileM][kTileK];
      std::int8_t b[kTileN][kTileK];
    } operands;
    std::int32_t epilogue[8][256];
  };
};

// 128x128 output tile with eight wave32 warps: each warp computes a 64x32
// subtile (4x2 16x16 accumulator fragments), sharing 128x64 activation and
// 128x64 weight tiles staged in shared memory per K step.
__global__ void __launch_bounds__(kTileThreads)
    i8_rowwise_tiled_kernel(const std::int8_t* __restrict__ a, const float* __restrict__ a_scale,
                             const std::int8_t* __restrict__ b, const float* __restrict__ b_scale,
                             hip_bfloat16* __restrict__ c, int m, int n, int k,
                             const hip_bfloat16* __restrict__ bias) {
  __shared__ TiledShared sh;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blocks = n / kTileN;
  const int m_blocks = (m + kTileM - 1) / kTileM;
  const int group_span = kGroupM * n_blocks;
  const int linear = static_cast<int>(blockIdx.x);
  const int group_id = linear / group_span;
  const int first_m = group_id * kGroupM;
  const int group_m = min(m_blocks - first_m, kGroupM);
  const int rem = linear - group_id * group_span;
  const int block_m = first_m + (rem % group_m);
  const int block_n = rem / group_m;
  const int m0 = block_m * kTileM;
  const int n0 = block_n * kTileN;
  const int warp_m = m0 + (warp >> 2) * 64;
  const int warp_n = n0 + (warp & 3) * 32;

  fragment<accumulator, 16, 16, 32, std::int32_t> acc[4][2];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) fill_fragment(acc[mi][ni], 0);

  for (int k0 = 0; k0 < k; k0 += kTileK) {
#pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
      const int idx = tid + rep * kTileThreads;
      const int row = idx >> 2, chunk = idx & 3;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (m0 + row < m)
        v = *reinterpret_cast<const uint4*>(a + static_cast<std::size_t>(m0 + row) * k + k0 + chunk * 16);
      *reinterpret_cast<uint4*>(&sh.operands.a[row][chunk * 16]) = v;
    }
#pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
      const int idx = tid + rep * kTileThreads;
      const int row = idx >> 2, chunk = idx & 3;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (n0 + row < n)
        v = *reinterpret_cast<const uint4*>(b + static_cast<std::size_t>(n0 + row) * k + k0 + chunk * 16);
      *reinterpret_cast<uint4*>(&sh.operands.b[row][chunk * 16]) = v;
    }
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < kTileK; kk += 32) {
      fragment<matrix_a, 16, 16, 32, std::int8_t, row_major> fa[4];
      fragment<matrix_b, 16, 16, 32, std::int8_t, col_major> fb[2];
      const int am = warp_m - m0;
      const int bn = warp_n - n0;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) load_matrix_sync(fa[mi], &sh.operands.a[am + mi * 16][kk], kTileK);
      load_matrix_sync(fb[0], &sh.operands.b[bn][kk], kTileK);
      load_matrix_sync(fb[1], &sh.operands.b[bn + 16][kk], kTileK);
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        mma_sync(acc[mi][0], fa[mi], fb[0], acc[mi][0]);
        mma_sync(acc[mi][1], fa[mi], fb[1], acc[mi][1]);
      }
    }
    __syncthreads();
  }

  std::int32_t* tile = &sh.epilogue[warp][0];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      store_matrix_sync(tile, acc[mi][ni], 16, mem_row_major);
      __syncwarp(0xffffffffULL);
      const int col = lane & 15;
      const int out_col = warp_n + ni * 16 + col;
      const float ws = out_col < n ? b_scale[out_col] : 0.f;
      const float bv = (bias && out_col < n) ? static_cast<float>(bias[out_col]) : 0.f;
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int idx = lane + it * 32;
        const int r = idx >> 4;
        const int row = warp_m + mi * 16 + r;
        if (row < m && out_col < n) {
          float v = static_cast<float>(tile[idx]) * a_scale[row] * ws + bv;
          c[static_cast<std::size_t>(row) * n + out_col] = hip_bfloat16(v);
        }
      }
      __syncwarp(0xffffffffULL);
    }
  }

}

}  // namespace

void i8_rowwise_gemm(const std::int8_t* a, const float* a_scale,
                     const std::int8_t* b, const float* b_scale,
                     hip_bfloat16* c, int m, int n, int k,
                     hipStream_t stream, const hip_bfloat16* bias) {
  if (m >= kTileM && (n % kTileN) == 0 && (k % kTileK) == 0 && n > 0 && k > 0) {
    const int m_blocks = (m + kTileM - 1) / kTileM;
    const int n_blocks = n / kTileN;
    const int grid = m_blocks * n_blocks;
    i8_rowwise_tiled_kernel<<<grid, kTileThreads, 0, stream>>>(a, a_scale, b, b_scale, c, m, n, k, bias);
    return;
  }
  const dim3 block(128);
  const dim3 grid((n + 31) / 32, (m + 31) / 32);
  i8_rowwise_kernel<<<grid, block, 0, stream>>>(a, a_scale, b, b_scale, c, m, n, k, bias);
}

}  // namespace riverflash::hip
