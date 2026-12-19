// RiverFlash HIP H3 DiT dense attention.
// Full non-causal MHA (head_dim 128, bf16) over packed QKV rows with the
// upstream QK RMSNorm + packed bf16 RoPE. Q and K are prepared once into
// head-major bf16 buffers; attention uses a rocWMMA bf16 flash kernel with
// 128 query rows per block (8 warps), 32-key tiles and online softmax.
#include "kernels/attn/attn.h"

#include "core/check.h"
#include "kernels/attn/rows.cuh"
#include "kernels/attn/spark/buffers.h"
#include "kernels/attn/spark/reblock.h"

#include <hip/hip_bf16.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <rocwmma.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

struct SageDenseMask16;
extern "C" void launch_sage_quant_qk_int8(const void*, void*, void*, const void*, void*, void*, void*, int, int, int,
                                          int, int, int, int, int, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                          int, int, hipStream_t, const SageDenseMask16*);
extern "C" void launch_sage_quant_v_int8(const void*, void*, void*, int, int, int, int, int,
                                         int64_t, int64_t, int64_t, int, hipStream_t);
extern "C" void launch_sage_int8_attn(const void*, const void*, const void*, void*, const void*, const void*,
                                     const void*, const void*, int64_t, int64_t, int64_t, int64_t, int, int, int,
                                     int, int, int, int, int, int, int, int64_t, int64_t, int64_t, int64_t, int64_t,
                                     int64_t, int64_t, int64_t, int64_t, int64_t, float, int, hipStream_t);

namespace tela::attn {
namespace {

using namespace rocwmma;

constexpr int kBc = 32;
constexpr int kBr = 128;
constexpr int kWarps = 8;

__device__ __forceinline__ void load4(const __hip_bfloat16* p, int lane, float (&x)[4]) {
  unpack_bf16x4(*reinterpret_cast<const uint2*>(p + 4 * lane), x);
}

__device__ __forceinline__ void store4(__hip_bfloat16* p, int lane, const float (&x)[4]) {
  *reinterpret_cast<uint2*>(p + 4 * lane) = pack_bf16x4(x);
}

__global__ void __launch_bounds__(256)
prep_qk_kernel(const __hip_bfloat16* __restrict__ qkv, const __hip_bfloat16* __restrict__ q_norm,
               const __hip_bfloat16* __restrict__ k_norm, const __hip_bfloat16* __restrict__ rope, float eps, int rows,
               int padded_rows, int heads, __hip_bfloat16* __restrict__ qpre, __hip_bfloat16* __restrict__ kpre) {
  const int warp = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) >> 5;
  const int lane = int(threadIdx.x) & 31;
  if (warp >= padded_rows * heads) return;
  const int row = warp / heads, h = warp % heads;
  float q[4] = {0.f, 0.f, 0.f, 0.f}, k[4] = {0.f, 0.f, 0.f, 0.f};
  if (row < rows) {
    const int width = heads * head_dim;
    const __hip_bfloat16* base = qkv + std::size_t(row) * (3 * width);
    load4(base + h * head_dim, lane, q);
    load4(base + width + h * head_dim, lane, k);
    apply_norm_rope(q, q_norm, rope, eps, row, lane);
    apply_norm_rope(k, k_norm, rope, eps, row, lane);
  }
  const std::size_t off = (std::size_t(h) * padded_rows + row) * head_dim;
  store4(qpre + off, lane, q);
  store4(kpre + off, lane, k);
}

__global__ void __launch_bounds__(kWarps * 32)
attend_dense_kernel(const __hip_bfloat16* __restrict__ qkv, const __hip_bfloat16* __restrict__ qpre,
                    const __hip_bfloat16* __restrict__ kpre, int rows, int padded_rows, int heads,
                    __hip_bfloat16* __restrict__ out) {
  __shared__ __align__(16) hip_bfloat16 smem_k[kBc][head_dim];
  __shared__ __align__(16) hip_bfloat16 smem_v[kBc][head_dim];
  __shared__ __align__(16) hip_bfloat16 smem_p[kBr][kBc];

  const int tid = int(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int half = lane >> 4, col = lane & 15;
  const int h = int(blockIdx.y);
  const int q_block = int(blockIdx.x) * kBr;
  const int qrow0 = q_block + warp * 16;
  const int width = heads * head_dim;
  const float scale = 1.0f / sqrtf(float(head_dim));

  fragment<matrix_a, 16, 16, 16, hip_bfloat16, row_major> qf[8];
  const hip_bfloat16* qbase =
      reinterpret_cast<const hip_bfloat16*>(qpre) + (std::size_t(h) * padded_rows + qrow0) * head_dim;
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) load_matrix_sync(qf[kk], qbase + kk * 16, head_dim);

  fragment<accumulator, 16, 16, 16, float> o[8];
#pragma unroll
  for (int n = 0; n < 8; ++n) fill_fragment(o[n], 0.f);

  float m[8], l[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) m[i] = -INFINITY, l[i] = 0.f;

  const int kv_warps = kWarps * 32;
  for (int kt = 0; kt < rows; kt += kBc) {
    // Cooperative K/V tile load: 32 keys x 16 uint4 vectors each.
    for (int rep = 0; rep < 2; ++rep) {
      const int idx = tid + rep * kv_warps;
      const int r = idx >> 4, vec = idx & 15;
      const int key = kt + r;
      uint4 kraw = make_uint4(0, 0, 0, 0), vraw = make_uint4(0, 0, 0, 0);
      if (key < rows) {
        kraw = *reinterpret_cast<const uint4*>(kpre + (std::size_t(h) * padded_rows + key) * head_dim + vec * 8);
        vraw = *reinterpret_cast<const uint4*>(qkv + std::size_t(key) * (3 * width) + 2 * width +
                                               std::size_t(h) * head_dim + vec * 8);
      }
      *reinterpret_cast<uint4*>(&smem_k[r][vec * 8]) = kraw;
      *reinterpret_cast<uint4*>(&smem_v[r][vec * 8]) = vraw;
    }
    __syncthreads();

    fragment<accumulator, 16, 16, 16, float> s[2];
    fill_fragment(s[0], 0.f);
    fill_fragment(s[1], 0.f);
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        fragment<matrix_b, 16, 16, 16, hip_bfloat16, col_major> kb;
        load_matrix_sync(kb, &smem_k[n * 16][kk * 16], head_dim);
        mma_sync(s[n], qf[kk], kb, s[n]);
      }
    }

    const int valid = (rows - kt) < kBc ? (rows - kt) : kBc;
    const bool c0_valid = col < valid;
    const bool c1_valid = col + 16 < valid;

    fragment<matrix_a, 16, 16, 16, hip_bfloat16, row_major> pf[2];
    float alpha[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v0 = c0_valid ? s[0][i] : -INFINITY;
      float v1 = c1_valid ? s[1][i] : -INFINITY;
      float tmax = fmaxf(v0, v1);
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffULL, tmax, off));
      const float tmax_scaled = tmax * scale;
      const float new_m = fmaxf(m[i], tmax_scaled);
      alpha[i] = (m[i] > -INFINITY) ? expf(m[i] - new_m) : 0.f;
      const float p0 = c0_valid ? expf(v0 * scale - new_m) : 0.f;
      const float p1 = c1_valid ? expf(v1 * scale - new_m) : 0.f;
      float psum = p0 + p1;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) psum += __shfl_xor_sync(0xffffffffULL, psum, off);
      l[i] = l[i] * alpha[i] + psum;
      m[i] = new_m;

      const int rloc = warp * 16 + 2 * i + half;
      smem_p[rloc][col] = hip_bfloat16(p0);
      smem_p[rloc][col + 16] = hip_bfloat16(p1);
    }

#pragma unroll
    for (int n = 0; n < 8; ++n) {
#pragma unroll
      for (int i = 0; i < 8; ++i) o[n][i] *= alpha[i];
    }
    __syncwarp();

#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      load_matrix_sync(pf[kk], &smem_p[warp * 16][kk * 16], kBc);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        fragment<matrix_b, 16, 16, 16, hip_bfloat16, row_major> vb;
        load_matrix_sync(vb, &smem_v[kk * 16][n * 16], head_dim);
        mma_sync(o[n], pf[kk], vb, o[n]);
      }
    }
    __syncthreads();
  }

  __hip_bfloat16* dst_base = out + (std::size_t(qrow0) * heads + h) * head_dim;
#pragma unroll
  for (int n = 0; n < 8; ++n) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rloc = 2 * i + half;
      const int row = qrow0 + rloc;
      if (row >= rows) continue;
      const float inv = l[i] > 0.f ? 1.f / l[i] : 0.f;
      dst_base[(std::size_t(rloc) * heads) * head_dim + n * 16 + col] = __float2bfloat16_rn(o[n][i] * inv);
    }
  }
}

// ---- V8 attention: ComfyUI Sol-Attn (tau routing + SLA top-k) + BlockSparse ----
//
// Semantics follow comfy_kitchen's eager sol_attn reference (and the HIP/CUDA
// int8 kernels' block routing): block=64, block-mean K (kc), block-sum V (vc),
// k_mean=mean_blocks(kc), kc_var=mean_blocks((kc-k_mean)^2),
// colmean=(centroid @ (kc-k_mean)^T)*log2s, thr=tau*sqrt(sum(centroid^2*kc_var)*log2s^2+1e-6),
// exact if colmean>thr | diagonal band ±1 | sink key blocks | sink query blocks.
// SLA top-k keeps max(0,min(n-1,max(1,round(ratio*n)))) non-sink key blocks with
// ties at the cutoff kept. Non-exact blocks contribute one pooled term per query
// block with logit colmean and value vc (sum) weighted by the key-block length.
// Rows are reordered to ComfyUI's packed order using the layout engine_row table
// (logical -> engine) for Q/K/V preparation and output scatter.

constexpr int kV8Block = 64;
constexpr int kV8KvTile = 32;
constexpr float kV8Log2S = 0.12751743082459868f;  // 128^-0.5 * log2(e)

struct V8Workspace {
  __hip_bfloat16* qpre = nullptr;
  __hip_bfloat16* kpre = nullptr;
  __hip_bfloat16* vpre = nullptr;
  float* kc = nullptr;      // [heads, blocks, 128] initially block mean K, then kc - k_mean
  float* vc = nullptr;      // [heads, blocks, 128] block sum V
  float* centroid = nullptr;  // [heads, blocks, 128] block mean Q
  float* k_mean = nullptr;  // [heads, 128]
  float* kc_var = nullptr;   // [heads, 128]
  float* colmean = nullptr;  // [heads, blocks, blocks]
  std::uint32_t* masks = nullptr;  // [heads, blocks, words]
  int padded = 0, blocks = 0, words = 0;
  std::size_t bytes = 0;
};

std::size_t v8_align(std::size_t x) noexcept { return (x + 255u) & ~std::size_t(255u); }
int v8_div_up(int a, int b) noexcept { return (a + b - 1) / b; }

V8Workspace v8_carve(void* workspace, int rows, int heads) {
  V8Workspace w;
  const int blocks = v8_div_up(rows, kV8Block);
  const int padded = blocks * kV8Block;
  const int words = v8_div_up(blocks, 32);
  w.blocks = blocks;
  w.padded = padded;
  w.words = words;
  std::size_t used = 0;
  auto take = [&](std::size_t bytes) -> void* {
    void* p = workspace ? static_cast<char*>(workspace) + used : nullptr;
    used = v8_align(used + bytes);
    return p;
  };
  w.qpre = static_cast<__hip_bfloat16*>(
      take(std::size_t(heads) * std::size_t(padded) * head_dim * sizeof(__hip_bfloat16)));
  w.kpre = static_cast<__hip_bfloat16*>(
      take(std::size_t(heads) * std::size_t(padded) * head_dim * sizeof(__hip_bfloat16)));
  w.vpre = static_cast<__hip_bfloat16*>(
      take(std::size_t(heads) * std::size_t(padded) * head_dim * sizeof(__hip_bfloat16)));
  w.kc = static_cast<float*>(
      take(std::size_t(heads) * std::size_t(blocks) * head_dim * sizeof(float)));
  w.vc = static_cast<float*>(
      take(std::size_t(heads) * std::size_t(blocks) * head_dim * sizeof(float)));
  w.centroid = static_cast<float*>(
      take(std::size_t(heads) * std::size_t(blocks) * head_dim * sizeof(float)));
  w.k_mean = static_cast<float*>(take(std::size_t(heads) * head_dim * sizeof(float)));
  w.kc_var = static_cast<float*>(take(std::size_t(heads) * head_dim * sizeof(float)));
  w.colmean = static_cast<float*>(
      take(std::size_t(heads) * std::size_t(blocks) * std::size_t(blocks) * sizeof(float)));
  w.masks = static_cast<std::uint32_t*>(
      take(std::size_t(heads) * std::size_t(blocks) * std::size_t(words) * sizeof(std::uint32_t)));
  w.bytes = used;
  return w;
}

__global__ void __launch_bounds__(256)
v8_prep_kernel(const __hip_bfloat16* __restrict__ qkv, const __hip_bfloat16* __restrict__ q_norm,
               const __hip_bfloat16* __restrict__ k_norm, const __hip_bfloat16* __restrict__ rope, float eps,
               int rows, int padded, int heads, const std::int32_t* __restrict__ logical_to_engine,
               __hip_bfloat16* __restrict__ qpre, __hip_bfloat16* __restrict__ kpre,
               __hip_bfloat16* __restrict__ vpre) {
  const int warp = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) >> 5;
  const int lane = int(threadIdx.x) & 31;
  if (warp >= padded * heads) return;
  const int row = warp / heads, h = warp % heads;
  const std::size_t off = (std::size_t(h) * padded + row) * head_dim + 4 * lane;
  if (row >= rows) {
    *reinterpret_cast<uint2*>(qpre + off) = make_uint2(0u, 0u);
    *reinterpret_cast<uint2*>(kpre + off) = make_uint2(0u, 0u);
    *reinterpret_cast<uint2*>(vpre + off) = make_uint2(0u, 0u);
    return;
  }
  const int e = logical_to_engine[std::size_t(h) * rows + row];
  const int width = heads * head_dim;
  const __hip_bfloat16* base = qkv + std::size_t(e) * (3 * width);
  float q[4], k[4];
  load4(base + h * head_dim, lane, q);
  load4(base + width + h * head_dim, lane, k);
  apply_norm_rope(q, q_norm, rope, eps, e, lane);
  apply_norm_rope(k, k_norm, rope, eps, e, lane);
  *reinterpret_cast<uint2*>(qpre + off) = pack_bf16x4(q);
  *reinterpret_cast<uint2*>(kpre + off) = pack_bf16x4(k);
  *reinterpret_cast<uint2*>(vpre + off) =
      *reinterpret_cast<const uint2*>(base + 2 * width + h * head_dim + 4 * lane);
}

struct V8DenseWorkspace {
  __hip_bfloat16 *q, *k, *v, *output;
  std::int8_t *q_codes, *k_codes, *v_codes;
  float *q_scale, *k_scale, *v_scale;
  int* anchors;
  std::size_t bytes;
};

V8DenseWorkspace v8_dense_carve(void* workspace, int rows, int heads) {
  const int padded_q = v8_div_up(rows, 128) * 128;
  const int padded_k = v8_div_up(rows, 64) * 64;
  const std::size_t elems = std::size_t(heads) * rows * head_dim;
  std::size_t used = 0;
  auto alloc = [&]<typename T>(std::size_t n) -> T* {
    auto* p = workspace ? reinterpret_cast<T*>(static_cast<char*>(workspace) + used) : nullptr;
    used = v8_align(used + n * sizeof(T));
    return p;
  };
  return {alloc.operator()<__hip_bfloat16>(elems), alloc.operator()<__hip_bfloat16>(elems),
          alloc.operator()<__hip_bfloat16>(elems), alloc.operator()<__hip_bfloat16>(elems),
          alloc.operator()<std::int8_t>(elems), alloc.operator()<std::int8_t>(elems),
          alloc.operator()<std::int8_t>(std::size_t(heads) * padded_k * head_dim),
          alloc.operator()<float>(std::size_t(heads) * padded_q),
          alloc.operator()<float>(std::size_t(heads) * padded_k / 16),
          alloc.operator()<float>(std::size_t(heads) * head_dim), alloc.operator()<int>(heads), used};
}

__global__ void scatter_v8_dense(const __hip_bfloat16* input, const std::int32_t* order, int rows, int heads,
                                 __hip_bfloat16* out) {
  const int warp = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) / 32;
  if (warp >= rows * heads) return;
  const int row = warp % rows, head = warp / rows, col = 4 * (int(threadIdx.x) & 31);
  const auto dst = (std::size_t(order[warp]) * heads + head) * head_dim + col;
  *reinterpret_cast<uint2*>(out + dst) =
      *reinterpret_cast<const uint2*>(input + std::size_t(warp) * head_dim + col);
}

void attend_v8_dense(const Args& args, const Plan& plan, hipStream_t stream) {
  const int rows = args.rows, heads = args.heads;
  const auto w = v8_dense_carve(args.workspace, rows, heads);
  if (!args.workspace || args.workspace_bytes < w.bytes)
    throw std::runtime_error("V8 dense attention workspace is smaller than v8_dense_workspace_bytes()");
  constexpr int threads = 256, cta_k = 64, bf16 = 2;
  const int blocks = v8_div_up(rows * heads, threads / 32);
  const int padded_q = v8_div_up(rows, 128) * 128;
  const int padded_k = v8_div_up(rows, cta_k) * cta_k;
  const int groups = padded_k / 16;
  v8_prep_kernel<<<blocks, threads, 0, stream>>>(args.qkv, args.q_norm, args.k_norm, args.rope, args.eps, rows, rows,
                                                heads, plan.order, w.q, w.k, w.v);
  CUDA_CHECK(hipGetLastError());
  const int64_t stride = int64_t(rows) * head_dim;
  const int64_t batch_stride = stride * heads;
  const int64_t value_stride = int64_t(padded_k) * head_dim;
  launch_sage_quant_qk_int8(w.q, w.q_codes, w.q_scale, w.k, w.k_codes, w.k_scale, w.anchors, 1, heads, rows, padded_q,
                            heads, rows, groups, head_dim, batch_stride, stride, head_dim, batch_stride, stride,
                            head_dim, bf16, rows <= 256 ? 4 : 128, stream, nullptr);
  launch_sage_quant_v_int8(w.v, w.v_codes, w.v_scale, 1, heads, rows, head_dim, padded_k, batch_stride, stride, head_dim,
                           bf16, stream);
  launch_sage_int8_attn(w.q_codes, w.k_codes, w.v_codes, w.output, w.q_scale, w.k_scale, w.v_scale, nullptr, 0, 0, 0, 0,
                        -1, cta_k, 1, rows, rows, padded_q, heads, heads, head_dim, groups, batch_stride, stride,
                        batch_stride, stride, value_stride * heads, value_stride, padded_k, batch_stride, stride,
                        head_dim, 1.0f / std::sqrt(float(head_dim)), bf16, stream);
  CUDA_CHECK(hipGetLastError());
  scatter_v8_dense<<<blocks, threads, 0, stream>>>(w.output, plan.order, rows, heads, args.out);
  CUDA_CHECK(hipGetLastError());
}

__global__ void __launch_bounds__(128)
v8_block_stats_kernel(const __hip_bfloat16* __restrict__ qpre, const __hip_bfloat16* __restrict__ kpre,
                      const __hip_bfloat16* __restrict__ vpre, int rows, int padded, int blocks, int heads,
                      float* __restrict__ kc, float* __restrict__ vc, float* __restrict__ centroid) {
  const int b = int(blockIdx.x), h = int(blockIdx.y), d = int(threadIdx.x);
  if (d >= head_dim) return;
  const int row0 = b * kV8Block;
  const int len = (rows - row0) < kV8Block ? (rows - row0) : kV8Block;
  if (len <= 0) return;
  float ks = 0.f, vs = 0.f, qs = 0.f;
  for (int i = 0; i < len; ++i) {
    const std::size_t off = (std::size_t(h) * padded + row0 + i) * head_dim + d;
    ks += __bfloat162float(kpre[off]);
    vs += __bfloat162float(vpre[off]);
    qs += __bfloat162float(qpre[off]);
  }
  const std::size_t o = (std::size_t(h) * blocks + b) * head_dim + d;
  const float inv = 1.f / float(len);
  kc[o] = ks * inv;
  vc[o] = vs;
  centroid[o] = qs * inv;
}

__global__ void __launch_bounds__(128)
v8_kstats_kernel(float* __restrict__ kc, float* __restrict__ k_mean, float* __restrict__ kc_var, int blocks,
                 int heads) {
  const int h = int(blockIdx.x), d = int(threadIdx.x);
  if (d >= head_dim) return;
  float sum = 0.f;
  for (int b = 0; b < blocks; ++b) sum += kc[(std::size_t(h) * blocks + b) * head_dim + d];
  const float mean = sum / float(blocks);
  k_mean[std::size_t(h) * head_dim + d] = mean;
  float sq = 0.f;
  for (int b = 0; b < blocks; ++b) {
    const std::size_t o = (std::size_t(h) * blocks + b) * head_dim + d;
    const float v = kc[o] - mean;
    kc[o] = v;
    sq += v * v;
  }
  kc_var[std::size_t(h) * head_dim + d] = sq / float(blocks);
}

__device__ __forceinline__ std::uint32_t v8_float_ordered(float f) {
  const std::uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float v8_ordered_float(std::uint32_t o) {
  const std::uint32_t u = (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
  return __uint_as_float(u);
}

__global__ void __launch_bounds__(32)
v8_route_kernel(const float* __restrict__ centroid, const float* __restrict__ kcc,
                const float* __restrict__ kc_var, float* __restrict__ colmean, std::uint32_t* __restrict__ masks,
                int blocks, int heads, int words, int tau_mode, float tau, int topk_count, int sink_kv0,
                int sink_kv1, int sink_q0, int sink_q1) {
  const int qb = int(blockIdx.x), h = int(blockIdx.y);
  const int lane = int(threadIdx.x) & 31;
  const float* cb = centroid + (std::size_t(h) * blocks + qb) * head_dim + 4 * lane;
  const float c0 = cb[0], c1 = cb[1], c2 = cb[2], c3 = cb[3];
  float* cm = colmean + (std::size_t(h) * blocks + qb) * blocks;
  const float* kbase = kcc + std::size_t(h) * blocks * head_dim + 4 * lane;
  for (int kb = 0; kb < blocks; ++kb) {
    const float* k = kbase + std::size_t(kb) * head_dim;
    float dot = c0 * k[0] + c1 * k[1] + c2 * k[2] + c3 * k[3];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffULL, dot, off);
    if (lane == 0) cm[kb] = dot * kV8Log2S;
  }
  __threadfence_block();
  __syncwarp();
  const std::size_t mo = (std::size_t(h) * blocks + qb) * words;
  if (qb >= sink_q0 && qb < sink_q1) {
    for (int w = lane; w < words; w += 32) {
      std::uint32_t bits = 0xffffffffu;
      if (w == words - 1 && (blocks & 31)) bits = (1u << (blocks & 31)) - 1u;
      masks[mo + w] = bits;
    }
    return;
  }
  float thr = 0.f;
  if (tau_mode) {
    const float* vb = kc_var + std::size_t(h) * head_dim + 4 * lane;
    float var = c0 * c0 * vb[0] + c1 * c1 * vb[1] + c2 * c2 * vb[2] + c3 * c3 * vb[3];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(0xffffffffULL, var, off);
    thr = tau * sqrtf(var * kV8Log2S * kV8Log2S + 1e-6f);
  }
  float row_thr = -INFINITY;
  if (!tau_mode && topk_count > 0) {
    std::uint32_t prefix = 0u;
    for (int bit = 31; bit >= 0; --bit) {
      const std::uint32_t cand = prefix | (1u << bit);
      int count = 0;
      for (int kb = lane; kb < blocks; kb += 32) {
        if (kb >= sink_kv0 && kb < sink_kv1) continue;
        if (v8_float_ordered(cm[kb]) >= cand) ++count;
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) count += __shfl_xor_sync(0xffffffffULL, count, off);
      if (count >= topk_count) prefix = cand;
    }
    row_thr = v8_ordered_float(prefix);
  }
  __syncwarp();
  for (int w = 0; w < words; ++w) {
    const int kb = w * 32 + lane;
    bool ex = false;
    if (kb < blocks) {
      const bool sink = (kb >= sink_kv0 && kb < sink_kv1);
      const bool band = (kb >= qb - 1 && kb <= qb + 1);
      if (sink || band) ex = true;
      else if (tau_mode) ex = cm[kb] > thr;
      else if (topk_count > 0) ex = cm[kb] >= row_thr;
    }
    const std::uint32_t bits = __ballot_sync(0xffffffffULL, ex);
    if (lane == 0) masks[mo + w] = bits;
  }
}

struct V8AttendArgs {
  const __hip_bfloat16* qpre = nullptr;
  const __hip_bfloat16* kpre = nullptr;
  const __hip_bfloat16* vpre = nullptr;
  const float* k_mean = nullptr;
  const float* vc = nullptr;
  const float* colmean = nullptr;
  const std::uint32_t* masks = nullptr;
  const std::int32_t* logical_to_engine = nullptr;
  __hip_bfloat16* out = nullptr;
  int rows = 0, padded = 0, blocks = 0, heads = 0, words = 0;
};

__global__ void __launch_bounds__(128)
v8_attend_kernel(V8AttendArgs a) {
  __shared__ __align__(16) hip_bfloat16 smem_k[kV8KvTile][head_dim];
  __shared__ __align__(16) hip_bfloat16 smem_v[kV8KvTile][head_dim];
  __shared__ __align__(16) hip_bfloat16 smem_p[kV8Block][kV8KvTile];
  __shared__ float qkmean[kV8Block];

  const int tid = int(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int half = lane >> 4, col = lane & 15;
  const int h = int(blockIdx.y);
  const int qb = int(blockIdx.x);
  const int qrow0 = qb * kV8Block;

  const hip_bfloat16* qbase = reinterpret_cast<const hip_bfloat16*>(a.qpre) +
                              (std::size_t(h) * a.padded + qrow0 + warp * 16) * head_dim;
  fragment<matrix_a, 16, 16, 16, hip_bfloat16, row_major> qf[8];
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) load_matrix_sync(qf[kk], qbase + kk * 16, head_dim);

  if (tid < kV8Block) {
    float sum = 0.f;
    const int lrow = qrow0 + tid;
    if (lrow < a.rows) {
      const __hip_bfloat16* qr = a.qpre + (std::size_t(h) * a.padded + lrow) * head_dim;
      const float* km = a.k_mean + std::size_t(h) * head_dim;
      for (int d = 0; d < head_dim; ++d) sum += __bfloat162float(qr[d]) * km[d];
    }
    qkmean[tid] = sum;
  }
  __syncthreads();

  float m[8], l[8];
  fragment<accumulator, 16, 16, 16, float> o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) m[i] = -INFINITY, l[i] = 0.f;
#pragma unroll
  for (int n = 0; n < 8; ++n) fill_fragment(o[n], 0.f);

  const std::uint32_t* mask = a.masks + (std::size_t(h) * a.blocks + qb) * a.words;
  for (int kb = 0; kb < a.blocks; ++kb) {
    if (!((mask[kb >> 5] >> (kb & 31)) & 1u)) continue;
    const int keyrow0 = kb * kV8Block;
    const int len = (a.rows - keyrow0) < kV8Block ? (a.rows - keyrow0) : kV8Block;
    for (int t0 = 0; t0 < len; t0 += kV8KvTile) {
      const int valid = (len - t0) < kV8KvTile ? (len - t0) : kV8KvTile;
      for (int rep = 0; rep < 4; ++rep) {
        const int idx = tid + rep * 128;
        const int r = idx >> 4, vec = idx & 15;
        uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = make_uint4(0u, 0u, 0u, 0u);
        if (r < valid) {
          const std::size_t off = (std::size_t(h) * a.padded + keyrow0 + t0 + r) * head_dim + vec * 8;
          kraw = *reinterpret_cast<const uint4*>(a.kpre + off);
          vraw = *reinterpret_cast<const uint4*>(a.vpre + off);
        }
        *reinterpret_cast<uint4*>(&smem_k[r][vec * 8]) = kraw;
        *reinterpret_cast<uint4*>(&smem_v[r][vec * 8]) = vraw;
      }
      __syncthreads();

      fragment<accumulator, 16, 16, 16, float> s[2];
      fill_fragment(s[0], 0.f);
      fill_fragment(s[1], 0.f);
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          fragment<matrix_b, 16, 16, 16, hip_bfloat16, col_major> kb_f;
          load_matrix_sync(kb_f, &smem_k[n * 16][kk * 16], head_dim);
          mma_sync(s[n], qf[kk], kb_f, s[n]);
        }
      }

      const bool c0_valid = col < valid;
      const bool c1_valid = col + 16 < valid;
      fragment<matrix_a, 16, 16, 16, hip_bfloat16, row_major> pf[2];
      float alpha[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int qloc = warp * 16 + 2 * i + half;
        const float qkm = qkmean[qloc];
        const float v0 = c0_valid ? (s[0][i] - qkm) * kV8Log2S : -INFINITY;
        const float v1 = c1_valid ? (s[1][i] - qkm) * kV8Log2S : -INFINITY;
        float tmax = fmaxf(v0, v1);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffULL, tmax, off));
        const float new_m = fmaxf(m[i], tmax);
        alpha[i] = (m[i] > -INFINITY) ? exp2f(m[i] - new_m) : 0.f;
        const float p0 = c0_valid ? exp2f(v0 - new_m) : 0.f;
        const float p1 = c1_valid ? exp2f(v1 - new_m) : 0.f;
        float psum = p0 + p1;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) psum += __shfl_xor_sync(0xffffffffULL, psum, off);
        l[i] = l[i] * alpha[i] + psum;
        m[i] = new_m;
        const int rloc = warp * 16 + 2 * i + half;
        smem_p[rloc][col] = hip_bfloat16(p0);
        smem_p[rloc][col + 16] = hip_bfloat16(p1);
      }
#pragma unroll
      for (int n = 0; n < 8; ++n)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[n][i] *= alpha[i];
      __syncwarp();
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        load_matrix_sync(pf[kk], &smem_p[warp * 16][kk * 16], kV8KvTile);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          fragment<matrix_b, 16, 16, 16, hip_bfloat16, row_major> vb;
          load_matrix_sync(vb, &smem_v[kk * 16][n * 16], head_dim);
          mma_sync(o[n], pf[kk], vb, o[n]);
        }
      }
      __syncthreads();
    }
  }

  const float* cm = a.colmean + (std::size_t(h) * a.blocks + qb) * a.blocks;
  for (int kb = 0; kb < a.blocks; ++kb) {
    if ((mask[kb >> 5] >> (kb & 31)) & 1u) continue;
    const float t = cm[kb];
    const int len = (a.rows - kb * kV8Block) < kV8Block ? (a.rows - kb * kV8Block) : kV8Block;
    const float* vcrow = a.vc + (std::size_t(h) * a.blocks + kb) * head_dim;
    float vcs[8];
#pragma unroll
    for (int n = 0; n < 8; ++n) vcs[n] = vcrow[n * 16 + col];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float new_m = fmaxf(m[i], t);
      const float alpha_i = (m[i] > -INFINITY) ? exp2f(m[i] - new_m) : 0.f;
      const float p = exp2f(t - new_m);
      l[i] = fmaf(p, float(len), l[i] * alpha_i);
      m[i] = new_m;
#pragma unroll
      for (int n = 0; n < 8; ++n) o[n][i] = fmaf(p, vcs[n], o[n][i] * alpha_i);
    }
  }

  const std::int32_t* l2e = a.logical_to_engine + std::size_t(h) * a.rows;
#pragma unroll
  for (int n = 0; n < 8; ++n) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rloc = 2 * i + half;
      const int qr = qrow0 + warp * 16 + rloc;
      if (qr >= a.rows) continue;
      const int e = l2e[qr];
      const float inv = 1.f / fmaxf(l[i], 1e-30f);
      __hip_bfloat16* dst = a.out + (std::size_t(e) * a.heads + h) * head_dim + n * 16 + col;
      *dst = __float2bfloat16_rn(o[n][i] * inv);
    }
  }
}

void attend_v8(const Args& args, const Plan& plan, hipStream_t stream) {
  if (args.rows <= 0 || args.heads <= 0)
    throw std::runtime_error("attn::attend (v8): rows and heads must be positive");
  if (!args.qkv || !args.out || !args.q_norm || !args.k_norm || !args.rope)
    throw std::runtime_error("attn::attend (v8): packed qkv, q_norm, k_norm, rope and out are required");
  if (args.q != nullptr || args.k != nullptr || args.v != nullptr)
    throw std::runtime_error("attn::attend (v8): packed qkv is required");
  if (args.kv_rows > 0 && args.kv_rows != args.rows)
    throw std::runtime_error("attn::attend (v8): kv_rows must equal rows");
  if (!plan.order)
    throw std::runtime_error("attn::attend (v8): the layout engine_row table is missing");
  if (plan.rows.active_rows != args.rows || plan.rows.reuse != Reuse::none)
    throw std::runtime_error("attn::attend (v8): KV reuse / partial active rows are not supported");
  if (plan.keys == Keys::v8_dense) {
    attend_v8_dense(args, plan, stream);
    return;
  }
  const std::size_t need = v8_workspace_bytes(args.rows, args.heads);
  if (!args.workspace || args.workspace_bytes < need)
    throw std::runtime_error("attn::attend (v8): workspace smaller than v8_workspace_bytes()");

  const V8Workspace w = v8_carve(args.workspace, args.rows, args.heads);
  const int heads = args.heads, rows = args.rows;
  const int blocks = w.blocks;

  const int prep_warps = w.padded * heads;
  constexpr int kPrepWarps = 8;
  v8_prep_kernel<<<(prep_warps + kPrepWarps - 1) / kPrepWarps, kPrepWarps * 32, 0, stream>>>(
      args.qkv, args.q_norm, args.k_norm, args.rope, args.eps, rows, w.padded, heads, plan.order, w.qpre, w.kpre,
      w.vpre);
  CUDA_CHECK(hipGetLastError());

  v8_block_stats_kernel<<<dim3(unsigned(blocks), unsigned(heads)), 128, 0, stream>>>(
      w.qpre, w.kpre, w.vpre, rows, w.padded, blocks, heads, w.kc, w.vc, w.centroid);
  CUDA_CHECK(hipGetLastError());

  v8_kstats_kernel<<<unsigned(heads), 128, 0, stream>>>(w.kc, w.k_mean, w.kc_var, blocks, heads);
  CUDA_CHECK(hipGetLastError());

  const bool tau_mode = plan.keys == Keys::v8_tau;
  v8_route_kernel<<<dim3(unsigned(blocks), unsigned(heads)), 32, 0, stream>>>(
      w.centroid, w.kc, w.kc_var, w.colmean, w.masks, blocks, heads, w.words, tau_mode ? 1 : 0, plan.tau,
      plan.v8_topk_count, plan.v8_sink_kv0, plan.v8_sink_kv1, plan.v8_sink_q0, plan.v8_sink_q1);
  CUDA_CHECK(hipGetLastError());

  V8AttendArgs ka;
  ka.qpre = w.qpre;
  ka.kpre = w.kpre;
  ka.vpre = w.vpre;
  ka.k_mean = w.k_mean;
  ka.vc = w.vc;
  ka.colmean = w.colmean;
  ka.masks = w.masks;
  ka.logical_to_engine = plan.order;
  ka.out = args.out;
  ka.rows = rows;
  ka.padded = w.padded;
  ka.blocks = blocks;
  ka.heads = heads;
  ka.words = w.words;
  v8_attend_kernel<<<dim3(unsigned(blocks), unsigned(heads)), 128, 0, stream>>>(ka);
  CUDA_CHECK(hipGetLastError());
}

}  // namespace

std::size_t v8_workspace_bytes(int rows, int heads) {
  if (rows <= 0 || heads <= 0) return 0;
  return v8_carve(nullptr, rows, heads).bytes;
}

std::size_t v8_dense_workspace_bytes(int rows, int heads) {
  if (rows <= 0 || heads <= 0) return 0;
  return v8_dense_carve(nullptr, rows, heads).bytes;
}

std::size_t workspace_bytes(Path path, int rows, int heads, int kv_rows) {
  (void)path;
  if (rows <= 0 || heads <= 0) return 0;
  const int padded = (rows + kBr - 1) / kBr * kBr;
  // Prepared Q (bf16) + prepared K (bf16) for dense attention.
  const std::size_t dense = static_cast<std::size_t>(padded) * heads * head_dim * sizeof(__hip_bfloat16) * 2;
  const int eff_kv = kv_rows > 0 ? kv_rows : rows;
  if (kv_rows > 0 && kv_rows != rows) return dense;
  if (eff_kv < rows) return dense;
  if (rows < k_spark_min_sparse_rows || rows > k_spark_max_rows) return dense;
  return std::max({dense, spark_bytes(rows, heads), reblock_bytes(rows, heads)});
}

void attend(const Args& args, const Plan& plan, hipStream_t stream) {
  if (args.rows <= 0 || args.heads <= 0)
    throw std::runtime_error("attn::attend: rows and heads must be positive");
  if (args.path == Path::mma_fp8 || args.path == Path::mma_fp4)
    throw std::runtime_error("attn::attend: FP8/FP4 attention is not supported on gfx1151; use --quant attn=int8");
  if (plan.keys == Keys::listed)
    throw std::runtime_error("attn::attend: listed key tiles are not implemented on gfx1151");
  if (plan.keys == Keys::v8_tau || plan.keys == Keys::v8_topk || plan.keys == Keys::v8_dense) {
    attend_v8(args, plan, stream);
    return;
  }
  if (plan.keys == Keys::routed) {
    if (plan.rows.reuse != Reuse::none)
      throw std::runtime_error("attn::attend: KV reuse is not implemented on gfx1151 yet; run with reuse off");
    if (!args.qkv || !args.out)
      throw std::runtime_error("attn::attend: Spark requires packed qkv and out");
    if (args.q != nullptr || args.k != nullptr || args.v != nullptr)
      throw std::runtime_error("attn::attend: Spark requires packed qkv (separate q/k/v is not supported)");
    if (args.kv_rows > 0 && args.kv_rows != args.rows)
      throw std::runtime_error("attn::attend: Spark requires kv_rows == rows");
    if (!args.q_norm || !args.k_norm || !args.rope)
      throw std::runtime_error("attn::attend: Spark requires q_norm, k_norm and rope");
    if (!plan.order || !plan.query_permutation || !plan.key_permutation || plan.sparse_rows <= 0 || plan.topk <= 0.f)
      throw std::runtime_error("attn::attend: Spark routed plan is missing reblock permutations or sparse rows");
    const std::size_t need = spark_bytes(args.rows, args.heads);
    if (!args.workspace || args.workspace_bytes < need)
      throw std::runtime_error("attn::attend: Spark workspace smaller than spark_bytes()");
    if (plan.rows.active_rows <= 0 || plan.rows.active_rows > args.rows)
      throw std::runtime_error("attn::attend: active_rows outside [1, rows]");
    Source src = source(args, plan.rows.active_rows);
    SparkArgs spark{.rows = args.rows,
                    .heads = args.heads,
                    .video_tokens = plan.sparse_rows,
                    .topk = plan.topk,
                    .query_permutation = plan.query_permutation,
                    .key_permutation = plan.key_permutation};
    spark::run_spark_ordered(src, spark, plan.order, args.workspace, args.out, args.path, stream);
    return;
  }
  if (plan.rows.reuse != Reuse::none)
    throw std::runtime_error("attn::attend: KV reuse is not implemented on gfx1151 yet; run with reuse off");
  if (!args.qkv || !args.out)
    throw std::runtime_error("attn::attend: packed qkv and out are required (dense path)");
  if (args.q != nullptr || args.k != nullptr || args.v != nullptr)
    throw std::runtime_error("attn::attend: separate q/k/v not implemented on gfx1151; packed qkv expected");
  if (args.kv_rows > 0 && args.kv_rows != args.rows)
    throw std::runtime_error("attn::attend: dense non-square kv_rows is not implemented on gfx1151");
  if (!args.q_norm || !args.k_norm || !args.rope)
    throw std::runtime_error("attn::attend: H3 dense attention requires q_norm, k_norm and rope (use the dense path; the sparse path needs the same)");

  const int padded = (args.rows + kBr - 1) / kBr * kBr;
  // Dense attention only needs prepared Q and K (bf16); Spark/reblock workspace
  // may be larger, so size the split from the dense portion explicitly.
  const std::size_t need = static_cast<std::size_t>(padded) * args.heads * head_dim * sizeof(__hip_bfloat16) * 2;
  std::uint8_t* mem = static_cast<std::uint8_t*>(args.workspace);
  bool owned = false;
  if (mem == nullptr || args.workspace_bytes < need) {
    CUDA_CHECK(hipMalloc(&mem, need));
    owned = true;
  }
  const std::size_t half = need / 2;
  auto* qpre = reinterpret_cast<__hip_bfloat16*>(mem);
  auto* kpre = reinterpret_cast<__hip_bfloat16*>(mem + half);

  const int warps = padded * args.heads;
  prep_qk_kernel<<<(warps + kWarps - 1) / kWarps, kWarps * 32, 0, stream>>>(
      args.qkv, args.q_norm, args.k_norm, args.rope, args.eps, args.rows, padded, args.heads, qpre, kpre);
  CUDA_CHECK(hipGetLastError());

  const dim3 grid(unsigned(padded / kBr), unsigned(args.heads));
  attend_dense_kernel<<<grid, kWarps * 32, 0, stream>>>(args.qkv, qpre, kpre, args.rows, padded, args.heads,
                                                         args.out);
  CUDA_CHECK(hipGetLastError());

  if (owned) {
    CUDA_CHECK(hipStreamSynchronize(stream));
    CUDA_CHECK(hipFree(mem));
  }
}

}  // namespace tela::attn
