// gfx1151 INT8 ConvRot: 256-element 2D Walsh-Hadamard rotation (16x16) followed
// by one absmax scale per row, matching the upstream H3 INT8 ConvRot path.
#include "backend.h"

#include <cmath>

namespace riverflash::hip {
namespace {

constexpr int kSmemStride = 16 * 17;

__device__ __forceinline__ void rotate_group16(float (&v)[16], float* sm, int t) {
#pragma unroll
  for (int r = 0; r < 16; ++r) sm[t * 17 + r] = v[r];
  __syncthreads();
#pragma unroll
  for (int r = 0; r < 16; ++r) v[r] = sm[r * 17 + t];
  __syncthreads();
#pragma unroll
  for (int d2 = 0; d2 < 4; ++d2) {
    const float a0 = v[d2], a1 = v[d2 + 4], a2 = v[d2 + 8], a3 = v[d2 + 12];
    const float s = (a0 + a1) + (a2 + a3);
    v[d2] = s - 2.f * a3, v[d2 + 4] = s - 2.f * a2, v[d2 + 8] = s - 2.f * a1, v[d2 + 12] = s - 2.f * a0;
  }
#pragma unroll
  for (int q = 0; q < 16; q += 4) {
    const float a0 = v[q], a1 = v[q + 1], a2 = v[q + 2], a3 = v[q + 3];
    const float s = (a0 + a2) + (a1 + a3);
    v[q] = s - 2.f * a3, v[q + 1] = s - 2.f * a2, v[q + 2] = s - 2.f * a1, v[q + 3] = s - 2.f * a0;
  }
#pragma unroll
  for (int r = 0; r < 16; ++r) sm[t * 17 + r] = v[r];
  __syncthreads();
#pragma unroll
  for (int r = 0; r < 16; ++r) v[r] = sm[r * 17 + t];
  __syncthreads();
#pragma unroll
  for (int d0 = 0; d0 < 4; ++d0) {
    const float a0 = v[d0], a1 = v[d0 + 4], a2 = v[d0 + 8], a3 = v[d0 + 12];
    const float s = (a0 + a1) + (a2 + a3);
    v[d0] = s - 2.f * a3, v[d0 + 4] = s - 2.f * a2, v[d0 + 8] = s - 2.f * a1, v[d0 + 12] = s - 2.f * a0;
  }
#pragma unroll
  for (int q = 0; q < 16; q += 4) {
    const float a0 = v[q], a1 = v[q + 1], a2 = v[q + 2], a3 = v[q + 3];
    const float s = (a0 + a1) + (a2 + a3);
    v[q] = (s - 2.f * a3) * 0.0625f, v[q + 1] = (s - 2.f * a2) * 0.0625f;
    v[q + 2] = (s - 2.f * a1) * 0.0625f, v[q + 3] = (s - 2.f * a0) * 0.0625f;
  }
}

__device__ __forceinline__ float quant_noise(std::uint64_t i, std::uint64_t seed) {
  const std::uint64_t key = i + seed;
  const std::uint32_t state = (std::uint32_t(key) ^ std::uint32_t(key >> 32)) * 747796405u + 2891336453u;
  const std::uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return float(((word >> 22u) ^ word) >> 8) * 0x1.0p-24f;
}

// One warp per row. Two half-warps process two 256-element groups per iteration;
// the loop count is uniform so the block barrier is always reached.
template <bool Stochastic>
__global__ void convrot_quantize_kernel(const hip_bfloat16* __restrict__ x, std::int8_t* __restrict__ codes,
                                        float* __restrict__ scale, int cols, std::uint64_t seed) {
  __shared__ float smem[2 * kSmemStride];
  const int row = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const int sub = lane >> 4;
  const int t = lane & 15;
  float* sm = smem + sub * kSmemStride;
  const int groups = cols / 256;
  const int iters = (groups + 1) / 2;
  const hip_bfloat16* xr = x + static_cast<std::size_t>(row) * cols;
  std::int8_t* cr = codes + static_cast<std::size_t>(row) * cols;

  float peak = 0.0f;
  for (int it = 0; it < iters; ++it) {
    const int g = sub + it * 2;
    const bool active = g < groups;
    float v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      v[j] = active ? static_cast<float>(xr[g * 256 + t * 16 + j]) : 0.0f;
    }
    rotate_group16(v, sm, t);
    if (active) {
#pragma unroll
      for (int j = 0; j < 16; ++j) peak = fmaxf(peak, fabsf(v[j]));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffULL, peak, off));
  const float top = fmaxf(peak, 1e-30f);
  const float inverse = 127.0f / top;
  if (lane == 0) scale[row] = top / 127.0f;

  for (int it = 0; it < iters; ++it) {
    const int g = sub + it * 2;
    const bool active = g < groups;
    float v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      v[j] = active ? static_cast<float>(xr[g * 256 + t * 16 + j]) : 0.0f;
    }
    rotate_group16(v, sm, t);
    if (active) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        int q;
        if constexpr (Stochastic) {
          const std::size_t at = static_cast<std::size_t>(row) * cols + static_cast<std::size_t>(g) * 256 +
                                 static_cast<std::size_t>(t) * 16 + j;
          q = static_cast<int>(floorf(v[j] * inverse + quant_noise(at, seed)));
        } else {
          q = static_cast<int>(rintf(v[j] * inverse));
        }
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        cr[g * 256 + t * 16 + j] = static_cast<std::int8_t>(q);
      }
    }
  }
}

__global__ void convrot_dequantize_kernel(const std::int8_t* __restrict__ codes, const float* __restrict__ scale,
                                          float* __restrict__ out, int cols) {
  __shared__ float smem[2 * kSmemStride];
  const int row = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const int sub = lane >> 4;
  const int t = lane & 15;
  float* sm = smem + sub * kSmemStride;
  const int groups = cols / 256;
  const int iters = (groups + 1) / 2;
  const float row_scale = scale[row];
  const std::int8_t* cr = codes + static_cast<std::size_t>(row) * cols;
  float* orow = out + static_cast<std::size_t>(row) * cols;
  for (int it = 0; it < iters; ++it) {
    const int g = sub + it * 2;
    const bool active = g < groups;
    float v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      v[j] = active ? static_cast<float>(cr[g * 256 + t * 16 + j]) * row_scale : 0.0f;
    }
    rotate_group16(v, sm, t);
    if (active) {
#pragma unroll
      for (int j = 0; j < 16; ++j) orow[g * 256 + t * 16 + j] = v[j];
    }
  }
}

}  // namespace

void convrot_dequantize_f32(const std::int8_t* codes, const float* scale, float* out,
                            int rows, int cols, hipStream_t stream) {
  convrot_dequantize_kernel<<<rows, 32, 0, stream>>>(codes, scale, out, cols);
}

void convrot_quantize_bf16(const hip_bfloat16* x, std::int8_t* codes, float* scale,
                           int rows, int cols, hipStream_t stream) {
  convrot_quantize_kernel<false><<<rows, 32, 0, stream>>>(x, codes, scale, cols, 0);
}

void convrot_quantize_bf16_stochastic(const hip_bfloat16* x, std::int8_t* codes, float* scale,
                                      int rows, int cols, std::uint64_t seed, hipStream_t stream) {
  convrot_quantize_kernel<true><<<rows, 32, 0, stream>>>(x, codes, scale, cols, seed);
}

}  // namespace riverflash::hip
