#include "hip/hip_runtime.h"
#include "kernels/attn/spark/reblock_project.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/launch.cuh"
#include "kernels/attn/rows.cuh"

#include <rocwmma.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace tela::attn {
namespace {

constexpr int k_leaf = tile;
constexpr int k_gram_threads = 1024;

__host__ __device__ constexpr int gram_offset(int row) {
  const int group = row / 4;
  return 8 * group * (group + 1) + (row % 4) * 4 * (group + 1);
}

constexpr int k_gram_elements = gram_offset(head_dim);
constexpr int k_project_warps = 7;
constexpr int k_project_threads = k_project_warps * 32;
constexpr int k_project_rows = k_project_warps * 16;
constexpr int k_project_pad = 8;
constexpr int k_project_tri_blocks = (head_dim / 16) * (head_dim / 16 + 1) / 2;
constexpr int k_project_chunks = 4;

std::pair<std::uint64_t, std::uint64_t> hilbert_distance(std::array<std::uint64_t, 3> v, int bits) {
  for (std::uint64_t q = std::uint64_t(1) << (bits - 1); q > 1; q >>= 1) {
    const std::uint64_t mask = q - 1;
    for (int axis = 0; axis < 3; ++axis) {
      if (v[axis] & q) {
        v[0] ^= mask;
      } else {
        const std::uint64_t exchange = (v[0] ^ v[axis]) & mask;
        v[0] ^= exchange;
        v[axis] ^= exchange;
      }
    }
  }
  v[1] ^= v[0];
  v[2] ^= v[1];
  std::uint64_t exchange = 0;
  for (std::uint64_t q = std::uint64_t(1) << (bits - 1); q > 1; q >>= 1)
    if (v[2] & q) exchange ^= q - 1;
  for (auto& x : v) x ^= exchange;
  std::uint64_t hi = 0, lo = 0;
  for (int bit = bits - 1; bit >= 0; --bit) {
    for (int axis = 0; axis < 3; ++axis) {
      hi = (hi << 1) | (lo >> 63);
      lo = (lo << 1) | ((v[axis] >> bit) & std::uint64_t(1));
    }
  }
  return {hi, lo};
}

__device__ __forceinline__ float round_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

template <bool from_samples>
__global__ void __launch_bounds__(k_gram_threads)
    factor_kernel(const Source src, const __hip_bfloat16* q_samples, const Domain domain, __hip_bfloat16* factor) {
  extern __shared__ __align__(16) float smem[];
  float* m = smem;
  float* batch = smem + k_gram_elements;
  float* mean = batch + 32 * head_dim;
  __shared__ float ridge, diagonal;
  const int h = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int count = domain.video_tokens / k_leaf;
  const int i = threadIdx.x >> 3, group = threadIdx.x & 7;
  float* gram = m + gram_offset(i);
  float sum_col = 0.f;
  for (int col = group * 4; col <= i; col += 32)
    *reinterpret_cast<float4*>(gram + col) = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int first = 0; first < count; first += 32) {
    if (first + warp < count) {
      float x[4];
      if constexpr (from_samples) {
        unpack_bf16x4(
            *reinterpret_cast<const uint2*>(q_samples + (std::size_t(first + warp) * domain.heads + h) * head_dim + 4 * lane),
            x);
      } else {
        load_head_row(src.q, src.q_norm, src, domain.rows[domain.samples[first + warp]], h, lane, x);
      }
      for (int k = 0; k < 4; ++k) batch[warp * head_dim + 4 * lane + k] = round_bf16(x[k]);
    }
    __syncthreads();
    const int n_rows = min(32, count - first);
    if (threadIdx.x < head_dim) {
      for (int r = 0; r < n_rows; ++r) sum_col += batch[r * head_dim + threadIdx.x];
    }
    for (int col = group * 4; col <= i; col += 32) {
      float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
      for (int r = 0; r < n_rows; ++r) {
        const float xi = batch[r * head_dim + i];
        const float4 xj = *reinterpret_cast<const float4*>(&batch[r * head_dim + col]);
        p0 = fmaf(xi, xj.x, p0);
        p1 = fmaf(xi, xj.y, p1);
        p2 = fmaf(xi, xj.z, p2);
        p3 = fmaf(xi, xj.w, p3);
      }
      float* dst = gram + col;
      dst[0] += p0;
      dst[1] += p1;
      dst[2] += p2;
      dst[3] += p3;
    }
    __syncthreads();
  }
  const float inv_count = 1.f / float(count);
  if (threadIdx.x < head_dim) mean[threadIdx.x] = sum_col * inv_count;
  __syncthreads();
  const float mi = mean[i];
  for (int col = group * 4; col <= i; col += 32) {
    float* dst = gram + col;
    const float4 mj = *reinterpret_cast<const float4*>(mean + col);
    dst[0] = fmaf(-mi, mj.x, dst[0] * inv_count);
    dst[1] = fmaf(-mi, mj.y, dst[1] * inv_count);
    dst[2] = fmaf(-mi, mj.z, dst[2] * inv_count);
    dst[3] = fmaf(-mi, mj.w, dst[3] * inv_count);
  }
  __syncthreads();
  const int row = threadIdx.x;
  if (row < head_dim) {
    float& diag = m[gram_offset(row) + row];
    diag = fmaxf(diag, 0.f);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float trace = 0.f;
    for (int k = 0; k < head_dim; ++k) trace += m[gram_offset(k) + k];
    ridge = fmaxf(1e-3f * (trace / float(head_dim)), 1e-6f);
  }
  __syncthreads();
  if (row < head_dim) m[gram_offset(row) + row] += ridge;
  for (int j = 0; j < head_dim; ++j) {
    float s = 0.f;
    if (row >= j && row < head_dim) {
      float dot = 0.f;
      for (int k = 0; k < j; ++k) dot = fmaf(m[gram_offset(row) + k], m[gram_offset(j) + k], dot);
      s = m[gram_offset(row) + j] - dot;
      if (row == j) diagonal = sqrtf(fmaxf(s, 1e-12f));
    }
    __syncthreads();
    if (row > j && row < head_dim) m[gram_offset(row) + j] = __fdiv_rn(s, diagonal);
    if (row == j) m[gram_offset(j) + j] = diagonal;
    __syncthreads();
  }
  if (row < head_dim)
    for (int j = 0; j < head_dim; j += 2) {
      const __hip_bfloat162 pair = __floats2bfloat162_rn(j <= row ? m[gram_offset(row) + j] : 0.f,
                                                        j + 1 <= row ? m[gram_offset(row) + j + 1] : 0.f);
      *reinterpret_cast<__hip_bfloat162*>(&factor[(std::size_t(h) * head_dim + row) * head_dim + j]) = pair;
    }
}

template <bool from_int8>
__global__ void __launch_bounds__(256)
    project_kernel(const Source src, const std::int8_t* k_int8, const float* k_scale, const Domain domain,
                   const __hip_bfloat16* factor, __hip_bfloat16* kp, float* norms, int h0) {
  using namespace rocwmma;
  __shared__ __align__(16) hip_bfloat16 smem_a[16][head_dim];
  __shared__ __align__(16) float smem_out[8][16][16];
  const int h = h0 + int(blockIdx.x);
  const int first = int(blockIdx.y) * 16;
  const int n = domain.video_tokens;
  const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;

  for (int r = warp; r < 16; r += 8) {
    const int t = first + r;
    float x[4] = {0.f, 0.f, 0.f, 0.f};
    if (t < n) {
      const int e = domain.rows[t];
      if constexpr (from_int8) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(
            k_int8 + (std::size_t(e) * domain.heads + h) * head_dim + 4 * lane);
        const float sc = k_scale[std::size_t(e) * domain.heads + h];
        x[0] = float(static_cast<std::int8_t>(w & 0xffu)) * sc;
        x[1] = float(static_cast<std::int8_t>((w >> 8) & 0xffu)) * sc;
        x[2] = float(static_cast<std::int8_t>((w >> 16) & 0xffu)) * sc;
        x[3] = float(static_cast<std::int8_t>(w >> 24)) * sc;
      } else {
        load_head_row(src.k, src.k_norm, src, e, h, lane, x);
      }
    }
    const __hip_bfloat162 lo = __floats2bfloat162_rn(x[0], x[1]);
    const __hip_bfloat162 hi = __floats2bfloat162_rn(x[2], x[3]);
    *reinterpret_cast<uint2*>(&smem_a[r][4 * lane]) =
        make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
  }
  __syncthreads();

  const hip_bfloat16* fbase = reinterpret_cast<const hip_bfloat16*>(factor) + std::size_t(h) * head_dim * head_dim;
  fragment<accumulator, 16, 16, 16, float> c;
  fill_fragment(c, 0.f);
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    fragment<matrix_a, 16, 16, 16, hip_bfloat16, row_major> fa;
    load_matrix_sync(fa, &smem_a[0][kk * 16], head_dim);
    fragment<matrix_b, 16, 16, 16, hip_bfloat16, row_major> fb;
    load_matrix_sync(fb, fbase + std::size_t(kk * 16) * head_dim + warp * 16, head_dim);
    mma_sync(c, fa, fb, c);
  }
  store_matrix_sync(&smem_out[warp][0][0], c, 16, mem_row_major);
  __syncthreads();

  for (int idx = tid; idx < 16 * head_dim; idx += 256) {
    const int r = idx / head_dim, col = idx % head_dim;
    const int t = first + r;
    if (t >= n) continue;
    const float v = smem_out[col >> 4][r][col & 15];
    kp[(std::size_t(h) * n + t) * head_dim + col] = __float2bfloat16_rn(v);
  }
  for (int rr = 0; rr < 2; ++rr) {
    const int r = warp + rr * 8;
    const int t = first + r;
    if (t >= n) continue;
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = 4 * lane + j;
      const float f = __bfloat162float(__float2bfloat16_rn(smem_out[col >> 4][r][col & 15]));
      sum += f * f;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffULL, sum, off);
    if (lane == 0) norms[std::size_t(h) * n + t] = sum;
  }
}

}

std::vector<std::int32_t> hilbert_samples(std::array<int, 3> grid) {
  if (grid[0] <= 0 || grid[1] <= 0 || grid[2] <= 0)
    throw std::runtime_error("hilbert_samples: grid dimensions must be positive");
  const std::int64_t n01 = std::int64_t(grid[0]) * grid[1];
  if (n01 > std::numeric_limits<std::int32_t>::max() ||
      n01 > std::numeric_limits<std::int32_t>::max() / grid[2])
    throw std::runtime_error("hilbert_samples: grid volume exceeds int32 range");
  const std::int64_t n = n01 * grid[2];
  const int count = int(n / k_leaf);
  int bits = 1;
  const int max_dim = *std::max_element(grid.begin(), grid.end());
  while ((std::int64_t(1) << bits) < max_dim) ++bits;
  std::vector<std::pair<std::uint64_t, std::uint64_t>> distance(static_cast<std::size_t>(n));
  const std::int64_t stride0 = std::int64_t(grid[1]) * grid[2];
  for (std::int64_t i = 0; i < n; ++i) {
    distance[std::size_t(i)] = hilbert_distance(
        {std::uint64_t(i / stride0), std::uint64_t((i / grid[2]) % grid[1]), std::uint64_t(i % grid[2])}, bits);
  }
  std::vector<std::int32_t> order(static_cast<std::size_t>(n));
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](std::int32_t a, std::int32_t b) { return distance[std::size_t(a)] < distance[std::size_t(b)]; });
  std::vector<std::int32_t> samples(static_cast<std::size_t>(count));
  for (int c = 0; c < count; ++c) {
    const std::int64_t idx =
        std::min<std::int64_t>(std::int64_t(std::floor((double(c) + 0.5) * double(n) / double(count))), n - 1);
    samples[std::size_t(c)] = order[std::size_t(idx)];
  }
  return samples;
}

void fit_factor(const Source& src, const Domain& domain, __hip_bfloat16* factor, hipStream_t stream) {
  if (domain.video_tokens < k_spark_min_sparse_rows)
    throw std::runtime_error("fit_factor: " + std::to_string(domain.video_tokens) +
                             " video rows are fewer than the minimum " + std::to_string(k_spark_min_sparse_rows));
  if (domain.heads < 1 || domain.heads > 65535 || !domain.rows || !domain.samples || !factor)
    throw std::runtime_error("fit_factor: invalid heads or null tables/output");
  if (src.input == Input::centred)
    throw std::runtime_error("fit_factor: Input::centred is not supported");
  const std::size_t bytes = detail::factor_smem_bytes();
  if (std::size_t(tela::kernels::device_smem_per_block_optin()) < bytes)
    throw std::runtime_error("fit_factor: device opt-in shared memory smaller than factor kernel requirement");
  tela::kernels::configure_smem<factor_kernel<false>>(int(bytes));
  factor_kernel<false><<<domain.heads, k_gram_threads, bytes, stream>>>(src, nullptr, domain, factor);
  CUDA_CHECK(hipGetLastError());
}

namespace detail {

std::size_t factor_smem_bytes() noexcept {
  return (k_gram_elements + 32 * head_dim + head_dim) * sizeof(float);
}

std::size_t project_smem_bytes() noexcept {
  return std::size_t(16 * head_dim) * sizeof(hip_bfloat16) + std::size_t(8 * 16 * 16) * sizeof(float);
}

void launch_factor_samples(const __hip_bfloat16* q_samples, const Domain& domain, __hip_bfloat16* factor,
                           hipStream_t stream) {
  const std::size_t bytes = factor_smem_bytes();
  tela::kernels::configure_smem<factor_kernel<true>>(int(bytes));
  factor_kernel<true><<<domain.heads, k_gram_threads, bytes, stream>>>(Source{}, q_samples, domain, factor);
  CUDA_CHECK(hipGetLastError());
}

void launch_project(bool chunked, const Source& src, const std::int8_t* k_int8, const float* k_scale,
                    const Domain& domain, const __hip_bfloat16* factor, __hip_bfloat16* kp, float* norms,
                    hipStream_t stream) {
  const dim3 grid(domain.heads, div_up(domain.video_tokens, 16));
  if (chunked) {
    project_kernel<true><<<grid, 256, 0, stream>>>(src, k_int8, k_scale, domain, factor, kp, norms, 0);
  } else {
    project_kernel<false><<<grid, 256, 0, stream>>>(src, k_int8, k_scale, domain, factor, kp, norms, 0);
  }
  CUDA_CHECK(hipGetLastError());
}
}  // namespace detail
}  // namespace tela::attn
