// gfx1151 wave32 causal GQA flash attention in bf16/f32. One wave per (token, head).
// Online softmax over keys; K/V may have fewer heads than Q (GQA).
#include "backend.h"

#include <cmath>

namespace riverflash::hip {
namespace {

constexpr int kMaxPerLane = 8;  // head_dim up to 256 with 32 lanes

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffULL, v, off);
  return v;
}

__global__ void attn_kernel(const hip_bfloat16* __restrict__ q, const hip_bfloat16* __restrict__ k,
                            const hip_bfloat16* __restrict__ v, hip_bfloat16* __restrict__ o,
                            int tokens, int heads, int kv_heads, int dim, float scale) {
  const int warp = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int total = tokens * heads;
  if (warp >= total) return;
  const int t = warp / heads;
  const int h = warp % heads;
  const int hkv = h % kv_heads;
  const int per_lane = (dim + 31) >> 5;
  if (per_lane > kMaxPerLane) return;

  float q_local[kMaxPerLane];
  float acc[kMaxPerLane];
#pragma unroll
  for (int e = 0; e < kMaxPerLane; ++e) { q_local[e] = 0.0f; acc[e] = 0.0f; }
  const std::size_t qbase = (static_cast<std::size_t>(t) * heads + h) * dim;
  for (int e = 0; e < per_lane; ++e) {
    const int d = lane + e * 32;
    if (d < dim) q_local[e] = static_cast<float>(q[qbase + d]);
  }

  float m = -INFINITY;
  float l = 0.0f;
  for (int kt = 0; kt <= t; ++kt) {
    const std::size_t kbase = (static_cast<std::size_t>(kt) * kv_heads + hkv) * dim;
    float dot = 0.0f;
    for (int e = 0; e < per_lane; ++e) {
      const int d = lane + e * 32;
      if (d < dim) dot += q_local[e] * static_cast<float>(k[kbase + d]);
    }
    dot = warp_sum(dot) * scale;
    const float m_new = fmaxf(m, dot);
    const float alpha = expf(m - m_new);
    const float p = expf(dot - m_new);
    l = l * alpha + p;
    const std::size_t vbase = (static_cast<std::size_t>(kt) * kv_heads + hkv) * dim;
    for (int e = 0; e < per_lane; ++e) {
      const int d = lane + e * 32;
      if (d < dim) acc[e] = acc[e] * alpha + p * static_cast<float>(v[vbase + d]);
    }
    m = m_new;
  }

  const std::size_t obase = (static_cast<std::size_t>(t) * heads + h) * dim;
  const float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
  for (int e = 0; e < per_lane; ++e) {
    const int d = lane + e * 32;
    if (d < dim) o[obase + d] = hip_bfloat16(acc[e] * inv_l);
  }
}

}  // namespace

void attention_bf16(const hip_bfloat16* q, const hip_bfloat16* k, const hip_bfloat16* v,
                    hip_bfloat16* o, int t, int heads, int kv_heads, int dim,
                    hipStream_t stream) {
  const int warps = t * heads;
  const int warps_per_block = 4;
  const int blocks = (warps + warps_per_block - 1) / warps_per_block;
  const float scale = 1.0f / sqrtf(static_cast<float>(dim));
  attn_kernel<<<blocks, warps_per_block * 32, 0, stream>>>(q, k, v, o, t, heads, kv_heads, dim, scale);
}

}  // namespace riverflash::hip
