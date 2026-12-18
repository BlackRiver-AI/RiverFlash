// gfx1151 wave32 RMSNorm and rotary embedding. No NVIDIA intrinsics.
#include "backend.h"

namespace riverflash::hip {
namespace {

__global__ void rmsnorm_kernel(const hip_bfloat16* __restrict__ x, const hip_bfloat16* __restrict__ w,
                               hip_bfloat16* __restrict__ y, int rows, int cols, float eps) {
  const int warps_per_block = static_cast<int>(blockDim.x) >> 5;
  const int row = static_cast<int>(blockIdx.x) * warps_per_block + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (row >= rows) return;
  const hip_bfloat16* xr = x + static_cast<std::size_t>(row) * cols;
  hip_bfloat16* yr = y + static_cast<std::size_t>(row) * cols;
  float sum = 0.0f;
  for (int i = lane; i < cols; i += 32) {
    const float v = static_cast<float>(xr[i]);
    sum += v * v;
  }
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffULL, sum, off);
  const float inv = rsqrtf(sum / static_cast<float>(cols) + eps);
  for (int i = lane; i < cols; i += 32) {
    const float v = static_cast<float>(xr[i]) * inv * static_cast<float>(w[i]);
    yr[i] = hip_bfloat16(v);
  }
}

__global__ void rope_kernel(hip_bfloat16* __restrict__ x, const float* __restrict__ cos,
                            const float* __restrict__ sin, int rows, int heads, int dim) {
  const int pairs = dim >> 1;
  const long long total = static_cast<long long>(rows) * heads * pairs;
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int p = static_cast<int>(idx % pairs);
  const int h = static_cast<int>((idx / pairs) % heads);
  const int t = static_cast<int>(idx / (static_cast<long long>(pairs) * heads));
  const float c = cos[static_cast<std::size_t>(t) * pairs + p];
  const float s = sin[static_cast<std::size_t>(t) * pairs + p];
  const std::size_t base = (static_cast<std::size_t>(t) * heads + h) * dim;
  const float x0 = static_cast<float>(x[base + p]);
  const float x1 = static_cast<float>(x[base + p + pairs]);
  x[base + p] = hip_bfloat16(x0 * c - x1 * s);
  x[base + p + pairs] = hip_bfloat16(x0 * s + x1 * c);
}

}  // namespace

void rmsnorm_bf16(const hip_bfloat16* x, const hip_bfloat16* w, hip_bfloat16* y,
                  int rows, int cols, float eps, hipStream_t stream) {
  const int warps = (rows + 3) / 4;
  rmsnorm_kernel<<<warps, 128, 0, stream>>>(x, w, y, rows, cols, eps);
}

void rope_bf16(hip_bfloat16* x, const float* cos, const float* sin,
               int rows, int heads, int dim, hipStream_t stream) {
  const long long total = static_cast<long long>(rows) * heads * (dim >> 1);
  const int block = 256;
  const int grid = static_cast<int>((total + block - 1) / block);
  rope_kernel<<<grid, block, 0, stream>>>(x, cos, sin, rows, heads, dim);
}

}  // namespace riverflash::hip
