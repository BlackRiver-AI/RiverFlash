// RiverFlash HIP H3 DiT dense attention.
// The H3 dense path is full non-causal MHA over the packed rows with QK RMSNorm
// and the packed bf16 RoPE table (192 bf16/row). The row permutation in
// attn::Plan cancels for full attention (both queries and keys use it), so the
// engine can iterate engine rows directly and write the output at engine rows.
#include "kernels/attn/attn.h"

#include "core/check.h"
#include "kernels/attn/rows.cuh"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace tela::attn {
namespace {

__device__ __forceinline__ void load4(const __hip_bfloat16* p, int lane, float (&x)[4]) {
  unpack_bf16x4(*reinterpret_cast<const uint2*>(p + 4 * lane), x);
}

__device__ __forceinline__ void store4(__hip_bfloat16* p, int lane, const float (&x)[4]) {
  *reinterpret_cast<uint2*>(p + 4 * lane) = pack_bf16x4(x);
}

__global__ void prep_k_kernel(const __hip_bfloat16* __restrict__ qkv, const __hip_bfloat16* __restrict__ k_norm,
                              const __hip_bfloat16* __restrict__ rope, float eps, int rows, int heads,
                              float* __restrict__ kout) {
  const int warp = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (warp >= rows * heads) return;
  const int row = warp / heads, h = warp % heads;
  const int width = heads * head_dim;
  const __hip_bfloat16* kp = qkv + static_cast<std::size_t>(row) * (3 * width) + width + h * head_dim;
  float x[4];
  load4(kp, lane, x);
  apply_norm_rope(x, k_norm, rope, eps, row, lane);
  float4* dst = reinterpret_cast<float4*>(kout + (static_cast<std::size_t>(row) * heads + h) * head_dim);
  dst[lane] = make_float4(x[0], x[1], x[2], x[3]);
}

__global__ void attend_dense_kernel(const __hip_bfloat16* __restrict__ qkv, const __hip_bfloat16* __restrict__ q_norm,
                                    const __hip_bfloat16* __restrict__ rope, float eps,
                                    const float* __restrict__ kpre, int rows, int heads,
                                    __hip_bfloat16* __restrict__ out) {
  const int warp = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (warp >= rows * heads) return;
  const int qrow = warp / heads, h = warp % heads;
  const int width = heads * head_dim;
  const __hip_bfloat16* qp = qkv + static_cast<std::size_t>(qrow) * (3 * width) + h * head_dim;
  float q[4];
  load4(qp, lane, q);
  apply_norm_rope(q, q_norm, rope, eps, qrow, lane);

  const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float m = -INFINITY, l = 0.0f;
  for (int kt = 0; kt < rows; ++kt) {
    const float4 kv = reinterpret_cast<const float4*>(kpre + (static_cast<std::size_t>(kt) * heads + h) * head_dim)[lane];
    float k[4] = {kv.x, kv.y, kv.z, kv.w};
    float dot = q[0] * k[0] + q[1] * k[1] + q[2] * k[2] + q[3] * k[3];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffULL, dot, off);
    const float s = dot * scale;
    const float m_new = fmaxf(m, s);
    const float alpha = expf(m - m_new);
    const float p = expf(s - m_new);
    l = l * alpha + p;
    const __hip_bfloat16* vp = qkv + static_cast<std::size_t>(kt) * (3 * width) + 2 * width + h * head_dim;
    float v[4];
    load4(vp, lane, v);
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = acc[i] * alpha + p * v[i];
    m = m_new;
  }
  const float inv = l > 0.0f ? 1.0f / l : 0.0f;
  float y[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) y[i] = acc[i] * inv;
  store4(out + (static_cast<std::size_t>(qrow) * heads + h) * head_dim, lane, y);
}

}  // namespace

std::size_t workspace_bytes(Path path, int rows, int heads, int kv_rows) {
  (void)path;
  const int r = kv_rows > 0 ? std::max(rows, kv_rows) : rows;
  if (r <= 0 || heads <= 0) return 0;
  return static_cast<std::size_t>(r) * heads * head_dim * sizeof(float);
}

void attend(const Args& args, const Plan& plan, hipStream_t stream) {
  if (args.rows <= 0 || args.heads <= 0)
    throw std::runtime_error("attn::attend: rows and heads must be positive");
  if (plan.keys != Keys::all)
    throw std::runtime_error("attn::attend: Spark routed/listed attention is not available on gfx1151; use --spark off (dense)");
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

  const std::size_t need = workspace_bytes(args.path, args.rows, args.heads, 0);
  float* kpre = static_cast<float*>(args.workspace);
  bool owned = false;
  if (kpre == nullptr || args.workspace_bytes < need) {
    CUDA_CHECK(hipMalloc(&kpre, need));
    owned = true;
  }
  const int warps = args.rows * args.heads;
  constexpr int warps_per_block = 4;
  const int blocks = (warps + warps_per_block - 1) / warps_per_block;
  prep_k_kernel<<<blocks, warps_per_block * 32, 0, stream>>>(args.qkv, args.k_norm, args.rope, args.eps, args.rows,
                                                              args.heads, kpre);
  CUDA_CHECK(hipGetLastError());
  attend_dense_kernel<<<blocks, warps_per_block * 32, 0, stream>>>(args.qkv, args.q_norm, args.rope, args.eps,
                                                                    kpre, args.rows, args.heads, args.out);
  CUDA_CHECK(hipGetLastError());
  if (owned) {
    CUDA_CHECK(hipStreamSynchronize(stream));
    CUDA_CHECK(hipFree(kpre));
  }
}

}  // namespace tela::attn
