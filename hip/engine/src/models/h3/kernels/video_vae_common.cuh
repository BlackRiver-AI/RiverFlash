#include "hip/hip_runtime.h"
#pragma once

#include "kernels/common/reduce.cuh"
#include "kernels/linear/convrot.cuh"
#include "models/h3/kernels/video_vae_kernels.h"

#include <hip/hip_fp16.h>

namespace tela::linear::int4::detail {

inline constexpr unsigned long long kAllLanes = 0xffffffffULL;

template <int GroupSize>
__device__ __forceinline__ unsigned long long subgroup_mask() {
  const unsigned lane_id = threadIdx.x & 31u;
  if constexpr (GroupSize == 256) return kAllLanes;
  else if constexpr (GroupSize == 128) return 0xffffULL << (lane_id & 16u);
  else return 0xffULL << (lane_id & 24u);
}

__device__ __forceinline__ void hadamard_local8(float (&v)[8]) {
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  const float a4 = v[4] + v[5], a5 = v[4] - v[5], a6 = v[6] + v[7], a7 = v[6] - v[7];
  const float b0 = a0 + a2, b2 = a0 - a2, b1 = a1 + a3, b3 = a1 - a3;
  const float b4 = a4 + a6, b6 = a4 - a6, b5 = a5 + a7, b7 = a5 - a7;
  v[0] = b0 + b4; v[4] = b0 - b4;
  v[1] = b1 + b5; v[5] = b1 - b5;
  v[2] = b2 + b6; v[6] = b2 - b6;
  v[3] = b3 + b7; v[7] = b3 - b7;
}

template <int GroupSize>
__device__ __forceinline__ constexpr float hadamard_norm() {
  return (GroupSize == 256) ? 0.0625f : ((GroupSize == 128) ? 0.08838834764831845f : 0.125f);
}

template <int GroupSize>
__device__ __forceinline__ void walsh_hadamard_unscaled(float (&v)[8], int lane_in_grp) {
  static_assert(GroupSize == 64 || GroupSize == 128 || GroupSize == 256);
  hadamard_local8(v);
  const unsigned long long grp_mask = subgroup_mask<GroupSize>();
  constexpr int kMaxMask = (GroupSize == 256) ? 16 : ((GroupSize == 128) ? 8 : 4);
#pragma unroll
  for (int mask = 1; mask <= kMaxMask; mask <<= 1) {
    const bool neg = (lane_in_grp & mask) != 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float p = __shfl_xor_sync(grp_mask, v[j], mask);
      v[j] = neg ? (p - v[j]) : (v[j] + p);
    }
  }
}

template <int GroupSize>
__device__ __forceinline__ void walsh_hadamard(float (&v)[8], int lane_in_grp) {
  walsh_hadamard_unscaled<GroupSize>(v, lane_in_grp);
  constexpr float kNorm = hadamard_norm<GroupSize>();
#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] *= kNorm;
}

template <int GroupSize>
__device__ __forceinline__ std::uint32_t quantize_group_pack(const float (&v)[8], float clip_ratio,
                                                              __half& scale_out) {
  float pmax = 0.f, nmax = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    pmax = fmaxf(pmax, v[j]);
    nmax = fmaxf(nmax, -v[j]);
  }
  const unsigned long long grp_mask = subgroup_mask<GroupSize>();
  constexpr int kMaxMask = (GroupSize == 256) ? 16 : ((GroupSize == 128) ? 8 : 4);
#pragma unroll
  for (int mask = 1; mask <= kMaxMask; mask <<= 1) {
    pmax = fmaxf(pmax, __shfl_xor_sync(grp_mask, pmax, mask));
    nmax = fmaxf(nmax, __shfl_xor_sync(grp_mask, nmax, mask));
  }
  float s_raw = fmaxf(pmax * (1.f / 7.f), nmax * (1.f / 8.f)) * clip_ratio;
  s_raw = fminf(fmaxf(s_raw, 1e-7f), 65504.f);
  const __half s_h = __float2half_rn(s_raw);
  scale_out = s_h;
  const float inv_s = 1.f / __half2float(s_h);
  std::uint32_t packed = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float clamped = fminf(fmaxf(v[j] * inv_s, -8.f), 7.f);
    const std::uint32_t q = __float_as_uint(clamped + 12582912.0f) & 0xFu;
    packed |= (q << (4 * j));
  }
  return packed;
}

}  // namespace tela::linear::int4::detail

namespace tela::vae {

inline constexpr unsigned long long k_all_lanes = tela::linear::int4::detail::kAllLanes;

__device__ __forceinline__ void rms_norm_quant_int4_128(
    float (&v)[8], float ss, int row, const float* __restrict__ norm_w,
    std::uint8_t* __restrict__ q_codes, __half* __restrict__ q_scale_gn, int scale_stride) {
  const int tid = threadIdx.x, grp = tid >> 4, lane_in_grp = tid & 15, col0 = tid * 8;
  __shared__ float wbuf[8];
  const float rstd = rsqrtf(kernels::block_reduce_sum<256, false>(ss, wbuf) * (1.f / float(k_dec_dim)) + k_dec_eps);
  const float4 n0 = *reinterpret_cast<const float4*>(norm_w + col0);
  const float4 n1 = *reinterpret_cast<const float4*>(norm_w + col0 + 4);
  const float nw[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] *= rstd * nw[j];
  tela::linear::int4::detail::walsh_hadamard<128>(v, lane_in_grp);
  __half sh;
  const std::uint32_t packed = tela::linear::int4::detail::quantize_group_pack<128>(v, 1.0f, sh);
  reinterpret_cast<std::uint32_t*>(q_codes + std::size_t(row) * (k_dec_dim / 2))[tid] = packed;
  if (lane_in_grp == 0) q_scale_gn[std::size_t(grp) * scale_stride + row] = sh;
}

__device__ __forceinline__ void rms_norm_convrot_quant_int8(
    float (&v)[16], float ss, int row, const float* __restrict__ norm_w,
    std::int8_t* __restrict__ q_codes, float* __restrict__ q_scale) {
  __shared__ float smem[8 * linear::k_convrot_group16_smem_stride];
  __shared__ float wbuf_ss[4], wbuf_peak[4];
  const int tid = threadIdx.x, lane = tid & 31;
  const int hw = tid >> 4, t = tid & 15;
  const unsigned long long half_mask = (lane < 16) ? 0x0000ffffULL : 0xffff0000ULL;
  const float rstd =
      rsqrtf(kernels::block_reduce_sum<128, false>(ss, wbuf_ss) * (1.f / float(k_dec_dim)) + k_dec_eps);
  const float4* nw4 = reinterpret_cast<const float4*>(norm_w + tid * 16);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 nw = nw4[i];
    v[4 * i] *= rstd * nw.x;
    v[4 * i + 1] *= rstd * nw.y;
    v[4 * i + 2] *= rstd * nw.z;
    v[4 * i + 3] *= rstd * nw.w;
  }
  linear::rotate_group16(v, smem + hw * linear::k_convrot_group16_smem_stride, t, half_mask);
  float peak = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) peak = fmaxf(peak, fabsf(v[i]));
  const float top = fmaxf(kernels::block_reduce_max<128, false>(peak, wbuf_peak), 1e-30f);
  const float inv = 127.f / top;
  if (tid == 0) q_scale[row] = top / 127.f;
  uint4 packed;
  auto* dst = reinterpret_cast<std::int8_t*>(&packed);
#pragma unroll
  for (int i = 0; i < 16; ++i)
    dst[i] = static_cast<std::int8_t>(fminf(127.f, fmaxf(-127.f, rintf(v[i] * inv))));
  reinterpret_cast<uint4*>(q_codes + std::size_t(row) * k_dec_dim)[tid] = packed;
}

}  // namespace tela::vae
