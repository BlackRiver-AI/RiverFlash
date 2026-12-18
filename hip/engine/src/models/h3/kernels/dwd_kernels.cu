// RiverFlash HIP implementation of the native SolH3DWDHead kernels.
// Elementwise projection / expand / RoPE / QKV split / RGB unpatchify are
// direct HIP ports. Indexed window attention uses rocWMMA bf16 fragments with
// 64 query rows per block (4 warps, 16 rows each), 32-key tiles and online
// softmax, preserving the upstream gather-indexed window schedule and tail
// masking semantics.
#include "hip/hip_runtime.h"
#include "models/h3/kernels/dwd_kernels.h"

#include "core/check.h"
#include "core/math.h"

#include <hip/hip_bf16.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <rocwmma.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>

namespace tela::model::dwd {
namespace {

__global__ void project_norm_params_kernel(const float* __restrict__ t_emb, const float* __restrict__ weight,
                                           const float* __restrict__ bias, float* __restrict__ out) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= 2 * k_dit_hidden) return;
  double acc = double(bias[col]);
  const float* w_row = weight + std::size_t(col) * k_t_dim;
  for (int k = 0; k < k_t_dim; ++k) {
    const float tk = t_emb[k];
    acc = fma(double(tk / (1.f + expf(-tk))), double(w_row[k]), acc);
  }
  out[col] = __double2float_rn(acc);
}

__global__ void expand_permute_kernel(const __hip_bfloat16* __restrict__ src, int n_b, int ph, int pw,
                                      __hip_bfloat16* __restrict__ dst) {
  const int h = ph * 2, w = pw * 2;
  const std::size_t total = std::size_t(n_b) * h * w * k_dim;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int d = int(idx % k_dim);
  std::size_t rem = idx / k_dim;
  const int x = int(rem % w);
  rem /= w;
  const int y = int(rem % h);
  const int t = int(rem / h);
  const std::size_t src_row = (std::size_t(t) * ph + (y >> 1)) * pw + (x >> 1);
  const int src_col = (((y & 1) * 2 + (x & 1)) * k_dim) + d;
  dst[idx] = src[src_row * k_expand_dim + src_col];
}

__global__ void build_block_rope_kernel(int t0, int n_b, int h, int w, int shift_s, int shift_t,
                                        float2* __restrict__ rope) {
  const float inv_freq[8] = {
      1.0f,
      0.5623413251903491f,
      0.31622776601683794f,
      0.17782794100389228f,
      0.1f,
      0.05623413251903491f,
      0.03162277660168379f,
      0.01778279410038923f,
  };
  const int tok_rows = n_b * h * w;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (tok_rows + k_global) * k_rope_pairs) return;
  const int row = idx / k_rope_pairs, pair = idx % k_rope_pairs;
  if (row >= tok_rows) {
    rope[idx] = make_float2(1.f, 0.f);
    return;
  }
  const int x = row % w, rem = row / w, y = rem % h, t = t0 + rem / h;
  const int axis = pair / 8, freq_i = pair % 8;
  float coord = 0.f;
  if (axis == 0) coord = (float((t + shift_t) % k_block_t) + 0.5f) / float(k_block_t) * 2.f - 1.f;
  else if (axis == 1) coord = (float((y + shift_s) % k_window) + 0.5f) / float(k_window) * 2.f - 1.f;
  else coord = (float((x + shift_s) % k_window) + 0.5f) / float(k_window) * 2.f - 1.f;
  const float angle = 2.f * std::numbers::pi_v<float> * coord * inv_freq[freq_i];
  float s = 0.f, c = 1.f;
  sincosf(angle, &s, &c);
  rope[idx] = make_float2(c, s);
}

__global__ void split_rms_rope_qkv_kernel(const __hip_bfloat16* __restrict__ qkv, const float2* __restrict__ rope,
                                          int rows, __hip_bfloat16* __restrict__ q_dst,
                                          __hip_bfloat16* __restrict__ k_dst, __hip_bfloat16* __restrict__ v_dst) {
  const int rh = blockIdx.x;
  if (rh >= rows * k_heads) return;
  __shared__ float s_val[64];
  const int lane = threadIdx.x, row = rh / k_heads, head = rh % k_heads;
  const __hip_bfloat16* base = qkv + std::size_t(row) * k_qkv_dim + std::size_t(head) * (3 * k_head_dim);
  const std::size_t dst_off = std::size_t(rh) * k_head_dim;

  reinterpret_cast<__hip_bfloat162*>(v_dst + dst_off)[lane] =
      reinterpret_cast<const __hip_bfloat162*>(base + 2 * k_head_dim)[lane];

  const float2* rp = rope + std::size_t(row) * k_rope_pairs;
  for (int which = 0; which < 2; ++which) {
    const __hip_bfloat16* src = base + which * k_head_dim;
    __hip_bfloat16* dst = (which == 0 ? q_dst : k_dst) + dst_off;
    const float a = __bfloat162float(src[lane]), b = __bfloat162float(src[lane + 32]);
    float ss = a * a + b * b;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffULL, ss, off);
    const float inv = rsqrtf(ss / float(k_head_dim) + k_dec_eps);

    s_val[lane] = a * inv;
    s_val[lane + 32] = b * inv;
    __syncthreads();
    float out_lo = s_val[lane], out_hi = s_val[lane + 32];
    if (lane < k_rope_pairs) {
      const float2 cs = rp[lane];
      out_lo = s_val[lane] * cs.x - s_val[lane + k_rope_pairs] * cs.y;
    } else if (lane < 2 * k_rope_pairs) {
      const int p = lane - k_rope_pairs;
      const float2 cs = rp[p];
      out_lo = s_val[p] * cs.y + s_val[p + k_rope_pairs] * cs.x;
    }
    if (lane + 32 < 2 * k_rope_pairs) {
      const int p = lane + 32 - k_rope_pairs;
      const float2 cs = rp[p];
      out_hi = s_val[p] * cs.y + s_val[p + k_rope_pairs] * cs.x;
    }
    dst[lane] = __float2bfloat16_rn(out_lo);
    dst[lane + 32] = __float2bfloat16_rn(out_hi);
    __syncthreads();
  }
}

using namespace rocwmma;

constexpr int kTileQ = 64;
constexpr int kTileK = 32;
constexpr int kAttnWarps = 4;
constexpr float kAttnScale = 0.125f;  // 1 / sqrt(k_head_dim)

__global__ void __launch_bounds__(kAttnWarps * 32)
indexed_attn_kernel(const __hip_bfloat16* __restrict__ q_ring, const __hip_bfloat16* __restrict__ k_ring,
                    const __hip_bfloat16* __restrict__ v_ring, const int* __restrict__ q_idx,
                    const int* __restrict__ k_idx, const WindowDesc* __restrict__ descs,
                    const int* __restrict__ tile_win, const int* __restrict__ tile_q0, int total_tiles,
                    __hip_bfloat16* __restrict__ out_ring) {
  const int tile = int(blockIdx.x), head = int(blockIdx.y);
  if (tile >= total_tiles) return;
  const WindowDesc desc = descs[tile_win[tile]];
  const int q0 = tile_q0[tile];
  const int tid = int(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int half = lane >> 4, col = lane & 15;

  __shared__ __align__(16) hip_bfloat16 smem_q[kTileQ][k_head_dim];
  __shared__ __align__(16) hip_bfloat16 smem_k[kTileK][k_head_dim];
  __shared__ __align__(16) hip_bfloat16 smem_v[kTileK][k_head_dim];
  __shared__ __align__(16) hip_bfloat16 smem_p[kTileQ][kTileK];

  // Gather the 64 query rows for this tile into shared memory.
  for (int rep = 0; rep < 4; ++rep) {
    const int idx = tid + rep * kAttnWarps * 32;
    const int r = idx >> 3, vec = idx & 7;
    const int ql = q0 + r;
    uint4 raw = make_uint4(0, 0, 0, 0);
    if (ql < desc.q_len) {
      const int qrow = q_idx[desc.q_off + ql];
      raw = *reinterpret_cast<const uint4*>(
          q_ring + (std::size_t(qrow) * k_heads + head) * k_head_dim + vec * 8);
    }
    *reinterpret_cast<uint4*>(&smem_q[r][vec * 8]) = raw;
  }
  __syncthreads();

  fragment<matrix_a, 16, 16, 16, hip_bfloat16, row_major> qf[4];
  const hip_bfloat16* qbase = &smem_q[warp * 16][0];
  for (int kk = 0; kk < 4; ++kk) load_matrix_sync(qf[kk], qbase + kk * 16, k_head_dim);

  fragment<accumulator, 16, 16, 16, float> o[4];
  for (int n = 0; n < 4; ++n) fill_fragment(o[n], 0.f);
  float m[8], l[8];
  for (int i = 0; i < 8; ++i) m[i] = -INFINITY, l[i] = 0.f;

  for (int kt = 0; kt < desc.k_len; kt += kTileK) {
    // Gather K and V tiles cooperatively (indices resolve ring rows).
    for (int rep = 0; rep < 4; ++rep) {
      const int idx = tid + rep * kAttnWarps * 32;
      const int which = idx >> 8;  // 0: K, 1: V (32 rows * 8 uint4 = 256 each)
      const int sub = idx & 255;
      const int r = sub >> 3, vec = sub & 7;
      const int kl = kt + r;
      uint4 raw = make_uint4(0, 0, 0, 0);
      if (kl < desc.k_len) {
        const int krow = k_idx[desc.k_off + kl];
        const __hip_bfloat16* src = (which == 0 ? k_ring : v_ring) +
                                    (std::size_t(krow) * k_heads + head) * k_head_dim + vec * 8;
        raw = *reinterpret_cast<const uint4*>(src);
      }
      hip_bfloat16* dst = (which == 0 ? smem_k[r] : smem_v[r]);
      *reinterpret_cast<uint4*>(dst + vec * 8) = raw;
    }
    __syncthreads();

    fragment<accumulator, 16, 16, 16, float> s[2];
    fill_fragment(s[0], 0.f);
    fill_fragment(s[1], 0.f);
    for (int kk = 0; kk < 4; ++kk) {
      for (int n = 0; n < 2; ++n) {
        fragment<matrix_b, 16, 16, 16, hip_bfloat16, col_major> kb;
        load_matrix_sync(kb, &smem_k[n * 16][kk * 16], k_head_dim);
        mma_sync(s[n], qf[kk], kb, s[n]);
      }
    }

    const int valid = (desc.k_len - kt) < kTileK ? (desc.k_len - kt) : kTileK;
    const bool c0_valid = col < valid;
    const bool c1_valid = col + 16 < valid;

    fragment<matrix_a, 16, 16, 16, hip_bfloat16, row_major> pf[2];
    float alpha[8];
    for (int i = 0; i < 8; ++i) {
      const float v0 = c0_valid ? s[0][i] : -INFINITY;
      const float v1 = c1_valid ? s[1][i] : -INFINITY;
      float tmax = fmaxf(v0, v1);
      for (int off = 8; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffULL, tmax, off));
      const float tmax_scaled = tmax * kAttnScale;
      const float new_m = fmaxf(m[i], tmax_scaled);
      alpha[i] = (m[i] > -INFINITY) ? expf(m[i] - new_m) : 0.f;
      const float p0 = c0_valid ? expf(v0 * kAttnScale - new_m) : 0.f;
      const float p1 = c1_valid ? expf(v1 * kAttnScale - new_m) : 0.f;
      float psum = p0 + p1;
      for (int off = 8; off > 0; off >>= 1) psum += __shfl_xor_sync(0xffffffffULL, psum, off);
      l[i] = l[i] * alpha[i] + psum;
      m[i] = new_m;

      const int rloc = warp * 16 + 2 * i + half;
      smem_p[rloc][col] = hip_bfloat16(p0);
      smem_p[rloc][col + 16] = hip_bfloat16(p1);
    }

    for (int n = 0; n < 4; ++n)
      for (int i = 0; i < 8; ++i) o[n][i] *= alpha[i];
    __syncwarp();

    for (int kk = 0; kk < 2; ++kk) {
      load_matrix_sync(pf[kk], &smem_p[warp * 16][kk * 16], kTileK);
      for (int n = 0; n < 4; ++n) {
        fragment<matrix_b, 16, 16, 16, hip_bfloat16, row_major> vb;
        load_matrix_sync(vb, &smem_v[kk * 16][n * 16], k_head_dim);
        mma_sync(o[n], pf[kk], vb, o[n]);
      }
    }
    __syncthreads();
  }

  for (int i = 0; i < 8; ++i) {
    const int ql = q0 + warp * 16 + 2 * i + half;
    if (ql >= desc.q_len) continue;
    const int q_slot = q_idx[desc.q_off + ql];
    const float inv = l[i] > 0.f ? 1.f / l[i] : 0.f;
    __hip_bfloat16* dst = out_ring + (std::size_t(q_slot) * k_heads + head) * k_head_dim;
    for (int n = 0; n < 4; ++n)
      dst[n * 16 + col] = __float2bfloat16_rn(o[n][i] * inv);
  }
}

__global__ void unpatchify_rgb_kernel(const __hip_bfloat16* __restrict__ patches, int n_lat, int h, int w, int pt,
                                      std::uint8_t* __restrict__ rgb_out) {
  const float color_mean[3] = {-0.03f, -0.088f, -0.188f};
  const float color_std[3] = {0.458f, 0.448f, 0.45f};
  const int img_h = h * k_patch, img_w = w * k_patch;
  const std::size_t total = std::size_t(n_lat * pt) * img_h * img_w;
  const std::size_t pix = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pix >= total) return;
  const int px = int(pix % img_w);
  std::size_t rem = pix / img_w;
  const int py = int(rem % img_h), pf = int(rem / img_h);
  const std::size_t row = (std::size_t(pf / pt) * h + (py / k_patch)) * w + (px / k_patch);
  const __hip_bfloat16* pr = patches + row * (3 * pt * k_patch * k_patch);
  std::uint8_t* out = rgb_out + pix * 3;
  for (int c = 0; c < 3; ++c) {
    const int col = (((c * pt + (pf % pt)) * k_patch + (py % k_patch)) * k_patch) + (px % k_patch);
    const float v = fminf(fmaxf(__bfloat162float(pr[col]) * color_std[c] + color_mean[c], -1.f), 1.f);
    out[c] = std::uint8_t(min(max(int(rintf((v * 0.5f + 0.5f) * 255.f)), 0), 255));
  }
}

}  // namespace

void project_norm_params(const float* t_emb, const float* weight, const float* bias, float* out,
                         hipStream_t stream) {
  project_norm_params_kernel<<<blocks_for(2 * k_dit_hidden, 256), 256, 0, stream>>>(t_emb, weight, bias, out);
  CUDA_CHECK(hipGetLastError());
}

void expand_permute(const __hip_bfloat16* src, int n_b, int ph, int pw, __hip_bfloat16* dst,
                    hipStream_t stream) {
  if (n_b <= 0 || ph <= 0 || pw <= 0) return;
  const std::size_t total = std::size_t(n_b) * (ph * 2) * (pw * 2) * k_dim;
  expand_permute_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(src, n_b, ph, pw, dst);
  CUDA_CHECK(hipGetLastError());
}

void build_block_rope(int t0, int n_b, int h, int w, int shift_s, int shift_t, float2* rope,
                      hipStream_t stream) {
  const int total = (n_b * h * w + k_global) * k_rope_pairs;
  if (total <= 0) return;
  build_block_rope_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(t0, n_b, h, w, shift_s, shift_t, rope);
  CUDA_CHECK(hipGetLastError());
}

void split_rms_rope_qkv(const __hip_bfloat16* qkv, const float2* rope, int rows,
                        __hip_bfloat16* q_dst, __hip_bfloat16* k_dst, __hip_bfloat16* v_dst,
                        hipStream_t stream) {
  if (rows <= 0) return;
  split_rms_rope_qkv_kernel<<<rows * k_heads, 32, 0, stream>>>(qkv, rope, rows, q_dst, k_dst, v_dst);
  CUDA_CHECK(hipGetLastError());
}

void indexed_attend(const __hip_bfloat16* q_ring, const __hip_bfloat16* k_ring,
                    const __hip_bfloat16* v_ring, const int* q_idx, const int* k_idx,
                    const WindowDesc* descs, const int* tile_win, const int* tile_q0,
                    int total_tiles, __hip_bfloat16* out_ring, hipStream_t stream) {
  if (total_tiles <= 0) return;
  const dim3 grid{unsigned(total_tiles), unsigned(k_heads)};
  indexed_attn_kernel<<<grid, kAttnWarps * 32, 0, stream>>>(
      q_ring, k_ring, v_ring, q_idx, k_idx, descs, tile_win, tile_q0, total_tiles, out_ring);
  CUDA_CHECK(hipGetLastError());
}

void unpatchify_rgb(const __hip_bfloat16* patches, int n_lat, int h, int w, int pt,
                    std::uint8_t* rgb_out, hipStream_t stream) {
  if (n_lat <= 0 || h <= 0 || w <= 0 || pt <= 0) return;
  const std::size_t total = std::size_t(n_lat * pt) * (h * k_patch) * (w * k_patch);
  unpatchify_rgb_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(patches, n_lat, h, w, pt, rgb_out);
  CUDA_CHECK(hipGetLastError());
}

}  // namespace tela::model::dwd
