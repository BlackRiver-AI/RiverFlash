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

#include <cmath>
#include <stdexcept>
#include <string>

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

}  // namespace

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
