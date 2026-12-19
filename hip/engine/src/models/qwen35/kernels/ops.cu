#include "hip/hip_runtime.h"
#include "models/qwen35/kernels/ops.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/convrot.cuh"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace tela::qwen35::ops {
namespace {

constexpr int k_threads = 256;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffULL, v, off);
  return v;
}

__global__ void rms_norm_f32_kernel(const float* __restrict__ x, const float* __restrict__ weight, int rows, int cols,
                                    float eps, float* __restrict__ out) {
  // Exact PyTorch vectorized_layer_norm_kernel<float, float, true> reduction order:
  // blockDim = (warp lanes, threads_y), each thread accumulates 4-wide contiguous vectors,
  // warp shuffle-down tree, then the cross-warp shared-memory halving tree.
  const int row = int(blockIdx.x);
  if (row >= rows) return;
  const int tid = int(threadIdx.x);
  const int numx = int(blockDim.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int nvec = cols / 4;
  const float* src = x + std::size_t(row) * cols;
  float ss = 0.0f;
  for (int i = tid; i < nvec; i += numx) {
    const float* p = src + std::size_t(i) * 4;
    ss = ss + p[0] * p[0];
    ss = ss + p[1] * p[1];
    ss = ss + p[2] * p[2];
    ss = ss + p[3] * p[3];
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss = ss + __shfl_down_sync(0xffffffffULL, ss, off);
  __shared__ float warp_sum[8];
  if (lane == 0) warp_sum[warp] = ss;
  __syncthreads();
  if (tid == 0) {
    const int warps = numx >> 5;
    for (int off = warps / 2; off > 0; off /= 2)
      for (int y = 0; y < off; ++y) warp_sum[y] = warp_sum[y] + warp_sum[y + off];
    warp_sum[0] = warp_sum[0] / float(cols);
  }
  __syncthreads();
  const float inv = rsqrtf(warp_sum[0] + eps);
  float* dst = out + std::size_t(row) * cols;
  for (int i = tid; i < nvec; i += numx) {
    const float* p = src + std::size_t(i) * 4;
    const float* w = weight + std::size_t(i) * 4;
    float* d = dst + std::size_t(i) * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) d[j] = w[j] * (inv * p[j]);
  }
}

__global__ void gated_rmsnorm_silu_f32_kernel(const float* __restrict__ x, const float* __restrict__ gate,
                                              const float* __restrict__ weight, int rows, int cols, float eps,
                                              float* __restrict__ out) {
  // N=128 per head: one warp per row, one 4-wide vector per lane; exact PyTorch reduction.
  const int row = int(blockIdx.x);
  if (row >= rows) return;
  const int lane = int(threadIdx.x);
  const int nvec = cols / 4;
  const float* src = x + std::size_t(row) * cols;
  float ss = 0.0f;
  for (int i = lane; i < nvec; i += 32) {
    const float* p = src + std::size_t(i) * 4;
    ss = ss + p[0] * p[0];
    ss = ss + p[1] * p[1];
    ss = ss + p[2] * p[2];
    ss = ss + p[3] * p[3];
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss = ss + __shfl_down_sync(0xffffffffULL, ss, off);
  const float inv = rsqrtf(__shfl_sync(0xffffffffULL, ss, 0) / float(cols) + eps);
  const float* g = gate + std::size_t(row) * cols;
  float* dst = out + std::size_t(row) * cols;
  for (int i = lane; i < nvec; i += 32) {
    const float* p = src + std::size_t(i) * 4;
    const float* w = weight + std::size_t(i) * 4;
    const float* gp = g + std::size_t(i) * 4;
    float* d = dst + std::size_t(i) * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float gv = gp[j];
      const float silu = gv / (1.0f + expf(-gv));
      d[j] = (w[j] * (inv * p[j])) * silu;
    }
  }
}

__global__ void add_f32_kernel(float* __restrict__ x, const float* __restrict__ y, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) x[i] += y[i];
}

__global__ void swiglu_f32_kernel(const float* __restrict__ gate_up, float* __restrict__ out, int rows, int half) {
  const std::size_t total = std::size_t(rows) * std::size_t(half);
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += std::size_t(gridDim.x) * blockDim.x) {
    const int r = int(i / std::size_t(half));
    const int c = int(i - std::size_t(r) * std::size_t(half));
    const float* row = gate_up + std::size_t(r) * (2 * half);
    const float gv = row[c];
    out[i] = (gv / (1.0f + expf(-gv))) * row[half + c];
  }
}

__global__ void conv1d_silu_f32_kernel(const float* __restrict__ x, const float* __restrict__ weight, int tokens,
                                       int channels, int k, float* __restrict__ out) {
  const int c = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
  if (c >= channels) return;
  float w[8];
  for (int j = 0; j < k; ++j) w[j] = weight[std::size_t(c) * k + j];
  float hist[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int t = 0; t < tokens; ++t) {
    const float xt = x[std::size_t(t) * channels + c];
    // PyTorch conv_depthwise2d_forward_kernel_generic: acc from 0, kW increasing, in-range terms only.
    float value = 0.0f;
    for (int j = 0; j < k - 1; ++j) {
      const int src_t = t - (k - 1) + j;
      if (src_t >= 0)
        value = fmaf(w[j], hist[j], value);
    }
    value = fmaf(w[k - 1], xt, value);
    out[std::size_t(t) * channels + c] = value / (1.0f + expf(-value));
    for (int j = 0; j + 2 < k; ++j) hist[j] = hist[j + 1];
    hist[k - 2] = xt;
  }
}

__global__ void gdn_qk_norm_kernel(const float* __restrict__ conv, int conv_stride, int tokens, int key_dim,
                                   int key_heads, float* __restrict__ q_norm, float* __restrict__ k_norm) {
#pragma clang fp contract(off)
  // PyTorch F.normalize on [rows, 128] (NormTwoOps reduce_kernel, vectorize_input=4,
  // one warp per row, 4 contiguous elements/lane, ROCm increasing-offset shuffle tree).
  const int block = blockIdx.x;
  const int t = block / key_heads, kh = block % key_heads;
  if (t >= tokens) return;
  const int lane = int(threadIdx.x);
  const float* row = conv + std::size_t(t) * conv_stride;
  const float* qsrc = row + kh * 128 + lane * 4;
  const float* ksrc = row + key_dim + kh * 128 + lane * 4;
  float qs = ((qsrc[0] * qsrc[0] + qsrc[1] * qsrc[1]) + qsrc[2] * qsrc[2]) + qsrc[3] * qsrc[3];
  float ks = ((ksrc[0] * ksrc[0] + ksrc[1] * ksrc[1]) + ksrc[2] * ksrc[2]) + ksrc[3] * ksrc[3];
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    qs = __fadd_rn(qs, __shfl_down_sync(0xffffffffULL, qs, off));
    ks = __fadd_rn(ks, __shfl_down_sync(0xffffffffULL, ks, off));
  }
  qs = __shfl_sync(0xffffffffULL, qs, 0);
  ks = __shfl_sync(0xffffffffULL, ks, 0);
  // F.normalize clamps the norm before division, including on zero rows.
  const float qn = fmaxf(sqrtf(qs), 1.0e-12f);
  const float kn = fmaxf(sqrtf(ks), 1.0e-12f);
  const float qscale = float(1.0 / std::sqrt(128.0));
  const std::size_t base = std::size_t(t) * key_dim + std::size_t(kh) * 128 + lane * 4;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    q_norm[base + j] = __fmul_rn(__fdiv_rn(qsrc[j], qn), qscale);
    k_norm[base + j] = __fdiv_rn(ksrc[j], kn);
  }
}

__global__ void gdn_gates_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                 const float* __restrict__ a_log, const float* __restrict__ dt_bias, int tokens,
                                 int v_heads, float* __restrict__ g, float* __restrict__ beta) {
  const int t = blockIdx.x;
  const int h = threadIdx.x;
  if (t >= tokens || h >= v_heads) return;
  const float bv = b[std::size_t(t) * v_heads + h];
  beta[std::size_t(t) * v_heads + h] = 1.0f / (1.0f + expf(-bv));
  const float x = a[std::size_t(t) * v_heads + h] + dt_bias[h];
  const float sp = x > 20.0f ? x : log1pf(expf(x));
  g[std::size_t(t) * v_heads + h] = -expf(a_log[h]) * sp;
}

__global__ void mrope_table_kernel(const float* positions, int rows, float2* table) {
  const int row = blockIdx.x, pair = threadIdx.x;
  const int axis = (pair < 33 && pair % 3 == 1) ? 1 : ((pair < 30 && pair % 3 == 2) ? 2 : 0);
  const float inv_freq = 1.0f / powf(1.0e7f, float(pair) / 32.0f);
  const float angle = inv_freq * positions[std::size_t(axis) * rows + row];
  table[std::size_t(row) * 32 + pair] = make_float2(cosf(angle), sinf(angle));
}

__global__ void qk_norm_rope_f32_kernel(float* __restrict__ q, int q_heads, float* __restrict__ k, int kv_heads,
                                        int tokens, int head_dim, int rotary_dim, const float* __restrict__ q_weight,
                                        const float* __restrict__ k_weight, const float2* __restrict__ rope,
                                        float eps) {
  // Exact PyTorch N=256 RMSNorm reduction (threads_y=2, 64 threads): 4-wide vectors,
  // warp shuffle-down tree, cross-warp sum, rsqrtf; then partial split-half RoPE.
  const int t = int(blockIdx.x), h = int(blockIdx.y);
  const int total_heads = q_heads + kv_heads;
  if (t >= tokens || h >= total_heads) return;
  const bool is_q = h < q_heads;
  const int heads = is_q ? q_heads : kv_heads;
  const int hi = is_q ? h : h - q_heads;
  float* base = (is_q ? q : k) + (std::size_t(t) * heads + hi) * head_dim;
  const float* weight = is_q ? q_weight : k_weight;
  const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int nvec = head_dim / 4;
  float ss = 0.0f;
  if (tid < nvec) {
    const float* p = base + std::size_t(tid) * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) ss = fmaf(p[j], p[j], ss);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss = ss + __shfl_down_sync(0xffffffffULL, ss, off);
  __shared__ float warp_sum[2];
  if (lane == 0) warp_sum[warp] = ss;
  __syncthreads();
  const float inv = rsqrtf((warp_sum[0] + warp_sum[1]) / float(head_dim) + eps);
  if (tid < nvec) {
    const float* p = base + std::size_t(tid) * 4;
    const float* w = weight + std::size_t(tid) * 4;
    float* d = base + std::size_t(tid) * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) d[j] = w[j] * (inv * p[j]);
  }
  __syncthreads();
  if (tid < 32 && rotary_dim >= 64 && head_dim >= 64) {
    const float2 cs = rope[std::size_t(t) * 32 + tid];
    const float a = base[tid], b = base[tid + 32];
    // Match the HIP split-half RoPE kernel's rounded first product and FMA.
    base[tid] = fmaf(-b, cs.y, a * cs.x);
    base[tid + 32] = fmaf(b, cs.x, a * cs.y);
  }
}

__global__ void split_q_gate_kernel(const float* __restrict__ qg, float* __restrict__ q, float* __restrict__ gate,
                                    int tokens, int heads, int head_dim) {
  const int t = int(blockIdx.x), h = int(blockIdx.y);
  if (t >= tokens || h >= heads) return;
  const float* src = qg + (std::size_t(t) * heads + h) * (2 * head_dim);
  float* dq = q + (std::size_t(t) * heads + h) * head_dim;
  float* dg = gate + (std::size_t(t) * heads + h) * head_dim;
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    dq[d] = src[d];
    dg[d] = src[head_dim + d];
  }
}

__global__ void mul_sigmoid_kernel(float* __restrict__ x, const float* __restrict__ gate, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) x[i] *= 1.0f / (1.0f + expf(-gate[i]));
}

__global__ void add_scaled_stride_kernel(float* __restrict__ dst, const float* __restrict__ src, int rows, int cols,
                                         int dst_stride, int dst_off, float scale) {
#pragma clang fp contract(off)
  const std::size_t total = std::size_t(rows) * std::size_t(cols);
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += std::size_t(gridDim.x) * blockDim.x) {
    const int r = int(i / std::size_t(cols));
    const int c = int(i - std::size_t(r) * std::size_t(cols));
    dst[std::size_t(r) * dst_stride + dst_off + c] += scale * src[i];
  }
}

__global__ void scatter_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, const std::int32_t* rows,
                                   int count, int cols) {
  const int i = int(blockIdx.x);
  if (i >= count) return;
  const int row = rows[i];
  if (row < 0) return;
  const float* s = src + std::size_t(i) * cols;
  float* d = dst + std::size_t(row) * cols;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) d[c] = s[c];
}

// Exact Comfy hip_backend ConvRot-256 FP32 butterfly order (same as both fused and
// global-spill producers), two passes over the row (absmax, then codes), no LDS row cap.
__device__ __forceinline__ void convrot_fht256_group(const float* __restrict__ row_ptr, int group_col, int lane,
                                                     float* s0, float* s1, float out[4]) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
  const int base = lane * 4;
  const float xv0 = row_ptr[group_col + base + 0];
  const float xv1 = row_ptr[group_col + base + 1];
  const float xv2 = row_ptr[group_col + base + 2];
  const float xv3 = row_ptr[group_col + base + 3];
  s1[base + 0] = 0.5f * (((xv1 + xv0) + xv2) - xv3);
  s1[base + 1] = 0.5f * (((xv1 + xv0) - xv2) + xv3);
  s1[base + 2] = 0.5f * (((xv3 + xv2) + xv0) - xv1);
  s1[base + 3] = 0.5f * (((xv3 + xv2) - xv0) + xv1);
  __syncthreads();
  {
    const int b = (lane % 4) + (lane / 4) * 16;
    const float v0 = s1[b], v1 = s1[b + 4], v2 = s1[b + 8], v3 = s1[b + 12];
    const float y0 = ((v1 + v0) + v2) - v3;
    const float y1 = ((v1 + v0) - v2) + v3;
    const float y2 = (v0 - v1) + (v3 + v2);
    const float y3 = (v1 - v0) + (v3 + v2);
    s0[b] = 0.5f * y0;
    s0[b + 4] = 0.5f * y1;
    s0[b + 8] = 0.5f * y2;
    s0[b + 12] = 0.5f * y3;
  }
  __syncthreads();
  {
    const int b = (lane % 16) + (lane / 16) * 64;
    const float v0 = s0[b], v1 = s0[b + 16], v2 = s0[b + 32], v3 = s0[b + 48];
    const float y0 = ((v1 + v0) + v2) - v3;
    const float y1 = ((v1 + v0) - v2) + v3;
    const float y2 = (v0 - v1) + (v3 + v2);
    const float y3 = (v1 - v0) + (v3 + v2);
    s1[b] = 0.5f * y0;
    s1[b + 16] = 0.5f * y1;
    s1[b + 32] = 0.5f * y2;
    s1[b + 48] = 0.5f * y3;
  }
  __syncthreads();
  const float v0 = s1[lane], v1 = s1[lane + 64], v2 = s1[lane + 128], v3 = s1[lane + 192];
  const float y0 = ((v1 + v0) + v2) - v3;
  const float y1 = ((v1 + v0) - v2) + v3;
  const float y2 = (v0 - v1) + (v3 + v2);
  const float y3 = (v1 - v0) + (v3 + v2);
  out[0] = 0.5f * y0;
  out[1] = 0.5f * y1;
  out[2] = 0.5f * y2;
  out[3] = 0.5f * y3;
  __syncthreads();
}

__global__ void convrot_quantize_f32_kernel(const float* __restrict__ x, int cols,
                                           std::int8_t* __restrict__ codes,
                                           float* __restrict__ scales) {
  __shared__ float s0[256];
  __shared__ float s1[256];
  __shared__ float warp_max[2];
  const int row = int(blockIdx.x);
  const int lane = int(threadIdx.x);  // 64 threads
  const int n_groups = cols / 256;
  const float* row_ptr = x + std::size_t(row) * cols;
  float abs_max = 0.0f;
  for (int g = 0; g < n_groups; ++g) {
    float y[4];
    convrot_fht256_group(row_ptr, g * 256, lane, s0, s1, y);
    const float am = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
    abs_max = fmaxf(abs_max, am);
  }
  float v = abs_max;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffULL, v, off));
  if ((lane & 31) == 0) warp_max[lane >> 5] = v;
  __syncthreads();
  const float rowmax = fmaxf(fmaxf(warp_max[0], warp_max[1]), 1e-10f);
  const float scale = rowmax * (1.0f / 127.0f);
  // Comfy's HIP quantizer is built with -ffast-math: 127.0f / rowmax lowers to
  // v_rcp_f32(rowmax) * 127 (the inline asm below pins that rounded value).
  float inv = __builtin_amdgcn_rcpf(rowmax) * 127.0f;
  asm volatile("" : "+v"(inv));
  if (lane == 0) scales[row] = scale;
  for (int g = 0; g < n_groups; ++g) {
    float y[4];
    convrot_fht256_group(row_ptr, g * 256, lane, s0, s1, y);
    const int group_col = g * 256;
    const int positions[4] = {group_col + lane, group_col + lane + 64, group_col + lane + 128,
                              group_col + lane + 192};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int q = static_cast<int>(rintf(y[j] * inv));
      q = q < -127 ? -127 : (q > 127 ? 127 : q);
      codes[std::size_t(row) * cols + positions[j]] = static_cast<std::int8_t>(q);
    }
  }
}

__global__ void layer_norm_f32_kernel(const float* __restrict__ x, const float* __restrict__ weight,
                                     const float* __restrict__ bias, int rows, int cols, float eps,
                                     float* __restrict__ out) {
  __shared__ float red[16];
  const int row = int(blockIdx.x);
  if (row >= rows) return;
  const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int nwarps = int(blockDim.x) >> 5;
  const float* src = x + std::size_t(row) * cols;
  float sum = 0.0f, ss = 0.0f;
  for (int c = tid; c < cols; c += blockDim.x) {
    const float v = src[c];
    sum += v;
    ss = fmaf(v, v, ss);
  }
  sum = warp_sum(sum);
  ss = warp_sum(ss);
  if (lane == 0) { red[warp] = sum; red[8 + warp] = ss; }
  __syncthreads();
  if (warp == 0) {
    float s = lane < nwarps ? red[lane] : 0.0f;
    float q = lane < nwarps ? red[8 + lane] : 0.0f;
    s = warp_sum(s);
    q = warp_sum(q);
    if (lane == 0) {
      const float mean = s / float(cols);
      const float var = fmaxf(q / float(cols) - mean * mean, 0.0f);
      red[0] = mean;
      red[1] = rsqrtf(var + eps);
    }
  }
  __syncthreads();
  const float mean = red[0], inv = red[1];
  float* dst = out + std::size_t(row) * cols;
  for (int c = tid; c < cols; c += blockDim.x)
    dst[c] = (src[c] - mean) * inv * weight[c] + bias[c];
}

__global__ void gelu_tanh_kernel(float* __restrict__ x, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = x[i];
  const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
  const float t = tanhf(inner);
  x[i] = 0.5f * v * (1.0f + t);
}

__global__ void gelu_exact_kernel(float* __restrict__ x, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = x[i];
  x[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
}

__global__ void swiglu_pair_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                   float* __restrict__ out, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
  }
}

}  // namespace

void rms_norm_f32(const float* x, const float* weight, int rows, int cols, float eps, float* out, hipStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  if ((cols % 4) != 0) throw std::invalid_argument("rms_norm_f32: cols must be divisible by 4");
  int threads_y = 8;
  while (threads_y > 1 && (threads_y / 2) * 32 >= cols / 4) threads_y /= 2;
  rms_norm_f32_kernel<<<rows, threads_y * 32, 0, stream>>>(x, weight, rows, cols, eps, out);
  CUDA_CHECK(hipGetLastError());
}

void add_f32(float* x, const float* y, std::size_t n, hipStream_t stream) {
  if (n == 0) return;
  const int blocks = int((n + k_threads - 1) / k_threads);
  add_f32_kernel<<<blocks, k_threads, 0, stream>>>(x, y, n);
  CUDA_CHECK(hipGetLastError());
}

void swiglu_f32(const float* gate_up, float* out, int rows, int half_cols, hipStream_t stream) {
  if (rows <= 0 || half_cols <= 0) return;
  const std::size_t total = std::size_t(rows) * half_cols;
  const int blocks = int(std::min<std::size_t>(65535, (total + k_threads - 1) / k_threads));
  swiglu_f32_kernel<<<blocks, k_threads, 0, stream>>>(gate_up, out, rows, half_cols);
  CUDA_CHECK(hipGetLastError());
}

void gated_rmsnorm_silu_f32(const float* x, const float* gate, const float* weight, int rows, int cols, float eps,
                            float* out, hipStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  if ((cols % 4) != 0) throw std::invalid_argument("gated_rmsnorm_silu_f32: cols must be divisible by 4");
  gated_rmsnorm_silu_f32_kernel<<<rows, 32, 0, stream>>>(x, gate, weight, rows, cols, eps, out);
  CUDA_CHECK(hipGetLastError());
}

void conv1d_silu_f32(const float* x, const float* weight, int tokens, int channels, int k, float* out,
                     hipStream_t stream) {
  if (tokens <= 0 || channels <= 0) return;
  if (k <= 0 || k > 8) throw std::invalid_argument("conv1d_silu_f32: unsupported kernel size");
  const int blocks = (channels + k_threads - 1) / k_threads;
  conv1d_silu_f32_kernel<<<blocks, k_threads, 0, stream>>>(x, weight, tokens, channels, k, out);
  CUDA_CHECK(hipGetLastError());
}

void gdn_prepare_f32(const float* conv, int conv_stride, const float* a, const float* b, const float* a_log,
                     const float* dt_bias, int tokens, int key_dim, int v_heads, float* q_norm, float* k_norm,
                     float* g, float* beta, hipStream_t stream) {
  if (tokens <= 0) return;
  const int key_heads = key_dim / 128;
  gdn_qk_norm_kernel<<<tokens * key_heads, 32, 0, stream>>>(conv, conv_stride, tokens, key_dim, key_heads, q_norm,
                                                             k_norm);
  CUDA_CHECK(hipGetLastError());
  gdn_gates_kernel<<<tokens, 64, 0, stream>>>(a, b, a_log, dt_bias, tokens, v_heads, g, beta);
  CUDA_CHECK(hipGetLastError());
}

void mrope_table_f32(const float* positions, int rows, float2* table, hipStream_t stream) {
  if (rows <= 0) return;
  mrope_table_kernel<<<rows, 32, 0, stream>>>(positions, rows, table);
  CUDA_CHECK(hipGetLastError());
}

void qk_norm_rope_f32(float* q, int q_heads, float* k, int kv_heads, int tokens, int head_dim, int rotary_dim,
                      const float* q_weight, const float* k_weight, const float2* rope, float eps,
                      hipStream_t stream) {
  if (tokens <= 0) return;
  if (head_dim != 256) throw std::invalid_argument("qk_norm_rope_f32: expected head_dim 256");
  qk_norm_rope_f32_kernel<<<dim3(tokens, q_heads + kv_heads), 64, 0, stream>>>(
      q, q_heads, k, kv_heads, tokens, head_dim, rotary_dim, q_weight, k_weight, rope, eps);
  CUDA_CHECK(hipGetLastError());
}

void split_q_gate_f32(const float* qg, float* q, float* gate, int tokens, int heads, int head_dim, hipStream_t stream) {
  if (tokens <= 0) return;
  split_q_gate_kernel<<<dim3(tokens, heads), 256, 0, stream>>>(qg, q, gate, tokens, heads, head_dim);
  CUDA_CHECK(hipGetLastError());
}

void mul_sigmoid_f32(float* x, const float* gate, std::size_t n, hipStream_t stream) {
  if (n == 0) return;
  const int blocks = int(std::min<std::size_t>(65535, (n + k_threads - 1) / k_threads));
  mul_sigmoid_kernel<<<blocks, k_threads, 0, stream>>>(x, gate, n);
  CUDA_CHECK(hipGetLastError());
}

void add_scaled_stride_f32(float* dst, const float* src, int rows, int cols, int dst_stride, int dst_col_offset,
                           float scale, hipStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  const std::size_t total = std::size_t(rows) * std::size_t(cols);
  const int blocks = int(std::min<std::size_t>(65535, (total + k_threads - 1) / k_threads));
  add_scaled_stride_kernel<<<blocks, k_threads, 0, stream>>>(dst, src, rows, cols, dst_stride, dst_col_offset, scale);
  CUDA_CHECK(hipGetLastError());
}

void scatter_f32(float* dst, const float* src, const std::int32_t* rows, int count, int cols, hipStream_t stream) {
  if (count <= 0 || cols <= 0) return;
  scatter_f32_kernel<<<count, 256, 0, stream>>>(dst, src, rows, count, cols);
  CUDA_CHECK(hipGetLastError());
}

void convrot_quantize_f32(const float* x, int rows, int cols, std::int8_t* codes, float* scales, hipStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  if ((cols % 256) != 0) throw std::invalid_argument("convrot_quantize_f32: cols must be divisible by 256");
  convrot_quantize_f32_kernel<<<rows, 64, 0, stream>>>(x, cols, codes, scales);
  CUDA_CHECK(hipGetLastError());
}

void layer_norm_f32(const float* x, const float* weight, const float* bias, int rows, int cols, float eps, float* out,
                    hipStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  layer_norm_f32_kernel<<<rows, k_threads, 0, stream>>>(x, weight, bias, rows, cols, eps, out);
  CUDA_CHECK(hipGetLastError());
}

void gelu_tanh_f32(float* x, std::size_t n, hipStream_t stream) {
  if (n == 0) return;
  const int blocks = int(std::min<std::size_t>(65535, (n + k_threads - 1) / k_threads));
  gelu_tanh_kernel<<<blocks, k_threads, 0, stream>>>(x, n);
  CUDA_CHECK(hipGetLastError());
}

void gelu_exact_f32(float* x, std::size_t n, hipStream_t stream) {
  if (n == 0) return;
  const int blocks = int(std::min<std::size_t>(65535, (n + k_threads - 1) / k_threads));
  gelu_exact_kernel<<<blocks, k_threads, 0, stream>>>(x, n);
  CUDA_CHECK(hipGetLastError());
}

void swiglu_pair_f32(const float* gate, const float* up, float* out, int rows, int cols, hipStream_t stream) {
  const std::size_t n = std::size_t(rows) * std::size_t(cols);
  if (n == 0) return;
  const int blocks = int(std::min<std::size_t>(65535, (n + k_threads - 1) / k_threads));
  swiglu_pair_kernel<<<blocks, k_threads, 0, stream>>>(gate, up, out, n);
  CUDA_CHECK(hipGetLastError());
}

}  // namespace tela::qwen35::ops
