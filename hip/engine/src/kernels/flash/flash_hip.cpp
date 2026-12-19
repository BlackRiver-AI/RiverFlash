// RiverFlash HIP implementation of tela::flash::attend.
// Supports the full text-encoder / vision / video-VAE contract on gfx1151:
// packed or separate QKV, GQA, causal/full masks, segments, prefix KV,
// key bias (ln(w)), QK RMSNorm (weighted or unweighted) and float2 RoPE.
#include "hip/hip_runtime.h"
#include "kernels/flash/flash.h"

#include "core/check.h"
#include "core/math.h"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace tela::flash {
namespace {

template <class T>
struct Conv;

template <>
struct Conv<__hip_bfloat16> {
  static __device__ __forceinline__ float to(float v) { return v; }
  static __device__ __forceinline__ float load(__hip_bfloat16 v) { return __bfloat162float(v); }
  static __device__ __forceinline__ __hip_bfloat16 from(float v) { return __float2bfloat16_rn(v); }
};

template <>
struct Conv<__half> {
  static __device__ __forceinline__ float to(float v) { return v; }
  static __device__ __forceinline__ float load(__half v) { return __half2float(v); }
  static __device__ __forceinline__ __half from(float v) { return __float2half_rn(v); }
};

template <>
struct Conv<float> {
  static __device__ __forceinline__ float to(float v) { return v; }
  static __device__ __forceinline__ float load(float v) { return v; }
  static __device__ __forceinline__ float from(float v) { return v; }
};

template <int D, class T>
__device__ __forceinline__ void copy_head(T* dst, const T* src, int lane) {
  for (int d = lane; d < D; d += 32) dst[d] = src[d];
}

// Prepare pass: normalise and rotate Q/K in place, optionally write the
// prepared K/V into the prefix-KV cache layout [2*kv_heads][kv_rows][D].
template <int D, class T>
__global__ void __launch_bounds__(256) prepare_kernel(Args a) {
  constexpr int kIters = (D + 31) / 32;
  __shared__ float smem_row[8][D];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r = blockIdx.x;
  const int q_heads = a.q_heads, kv_heads = a.kv_heads;
  const int total_heads = q_heads + kv_heads + (a.kv_out != nullptr ? kv_heads : 0);
  const int slot = int(blockIdx.y) * 8 + warp;
  const int max_rows = max(a.rows, a.kv_rows);
  if (r >= max_rows || slot >= total_heads) return;

  const bool has_rope = (a.rope != nullptr && a.rope_pairs > 0);
  const bool is_v_copy = slot >= q_heads + kv_heads;
  if (is_v_copy) {
    if (r >= a.kv_rows) return;
    const int h = slot - q_heads - kv_heads;
    const T* src = reinterpret_cast<const T*>(a.v) + std::size_t(r) * a.kv_row_stride +
                   std::size_t(h) * a.kv_head_stride;
    T* dst = reinterpret_cast<T*>(a.kv_out) + (std::size_t(kv_heads + h) * a.kv_rows + r) * D;
    copy_head<D, T>(dst, src, lane);
    return;
  }

  const bool is_q = slot < q_heads;
  const int h = is_q ? slot : slot - q_heads;
  if (r >= (is_q ? a.rows : a.kv_rows)) return;
  if (is_q && a.norm == Norm::none && !has_rope) return;

  const long long r_stride = is_q ? a.row_stride : a.kv_row_stride;
  const long long h_stride = is_q ? a.head_stride : a.kv_head_stride;
  T* ptr = reinterpret_cast<T*>(is_q ? a.q : a.k) + std::size_t(r) * r_stride + std::size_t(h) * h_stride;
  T* kv_dst = (!is_q && a.kv_out != nullptr)
                  ? (reinterpret_cast<T*>(a.kv_out) + (std::size_t(h) * a.kv_rows + r) * D)
                  : nullptr;
  if (!is_q && a.norm == Norm::none && !has_rope) {
    if (kv_dst != nullptr) copy_head<D, T>(kv_dst, ptr, lane);
    return;
  }

  float v[kIters];
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < kIters; ++i) {
    const int d = lane + i * 32;
    const float x = d < D ? Conv<T>::load(ptr[d]) : 0.f;
    v[i] = x;
    ss = fmaf(x, x, ss);
  }
  float inv = 1.f;
  if (a.norm != Norm::none) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffULL, ss, off);
    inv = rsqrtf(ss / float(D) + a.eps);
  }
  if (a.norm == Norm::rms) {
#pragma unroll
    for (int i = 0; i < kIters; ++i) v[i] *= inv;
  } else if (a.norm == Norm::rms_weight) {
    const T* w = reinterpret_cast<const T*>(is_q ? a.q_norm : a.k_norm);
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      const int d = lane + i * 32;
      v[i] = d < D ? v[i] * inv * Conv<T>::load(w[d]) : 0.f;
    }
  }

  if (!has_rope) {
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      const int d = lane + i * 32;
      if (d < D) {
        const T out = Conv<T>::from(v[i]);
        ptr[d] = out;
        if (kv_dst != nullptr) kv_dst[d] = out;
      }
    }
    return;
  }

#pragma unroll
  for (int i = 0; i < kIters; ++i) {
    const int d = lane + i * 32;
    if (d < D) smem_row[warp][d] = v[i];
  }
  __syncwarp();
  const int p = a.rope_pairs;
  const float2* rope = a.rope + std::size_t(r) * p;
#pragma unroll
  for (int i = 0; i < kIters; ++i) {
    const int d = lane + i * 32;
    if (d >= D) continue;
    float out;
    if (d < p) {
      const float2 cs = rope[d];
      out = fmaf(smem_row[warp][d], cs.x, -(smem_row[warp][d + p] * cs.y));
    } else if (d < 2 * p) {
      const float2 cs = rope[d - p];
      out = fmaf(smem_row[warp][d - p], cs.y, smem_row[warp][d] * cs.x);
    } else {
      out = smem_row[warp][d];
    }
    const T t = Conv<T>::from(out);
    ptr[d] = t;
    if (kv_dst != nullptr) kv_dst[d] = t;
  }
}

template <int D, class T, bool IsCausal>
__global__ void __launch_bounds__(256) attend_kernel(Args a) {
  constexpr int kTile = (D >= 256) ? 16 : 32;
  constexpr int kIters = (D + 31) / 32;
  constexpr int kBq = 8;  // one query row per warp
  __shared__ T smem_k[kTile][D];
  __shared__ T smem_v[kTile][D];

  const int tid = int(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int h = int(blockIdx.y);
  const int ratio = a.q_heads / a.kv_heads;
  const int kv_h = h / ratio;
  const float inv_sqrt = 1.0f / sqrtf(float(D));

  int seg_begin = 0, seg_end = a.rows, q_local0 = int(blockIdx.x) * kBq;
  if (a.segments != nullptr && a.segment_count > 1) {
    int acc = 0, sb = 0, se = 0, ql = -1;
    for (int s = 0; s < a.segment_count; ++s) {
      const int b = a.segments[s], e = a.segments[s + 1];
      const int nt = (e - b + kBq - 1) / kBq;
      if (int(blockIdx.x) < acc + nt) {
        sb = b;
        se = e;
        ql = (int(blockIdx.x) - acc) * kBq;
        break;
      }
      acc += nt;
    }
    if (ql < 0) return;
    seg_begin = sb;
    seg_end = se;
    q_local0 = ql;
  } else {
    if (q_local0 >= seg_end) return;
  }
  const int seg_len = seg_end - seg_begin;
  const int ql = q_local0 + warp;
  const bool valid_q = ql < seg_len;
  const int qg = seg_begin + ql;

  float qf[kIters];
  float o[kIters];
#pragma unroll
  for (int i = 0; i < kIters; ++i) qf[i] = 0.f, o[i] = 0.f;
  if (valid_q) {
    const T* qp = reinterpret_cast<const T*>(a.q) + std::size_t(qg) * a.row_stride +
                  std::size_t(h) * a.head_stride;
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      const int d = lane + i * 32;
      qf[i] = d < D ? Conv<T>::load(qp[d]) : 0.f;
    }
  }
  float m = -INFINITY, l = 0.f;

  const bool segmented = (a.segments != nullptr && a.segment_count > 1);
  const int kv_len = segmented ? seg_len : a.kv_rows;
  const int prefix_rows = (a.prefix != nullptr && a.prefix_rows > 0) ? a.prefix_rows : 0;
  const int total_keys = prefix_rows + kv_len;
  const int p_stride = a.prefix_stride > 0 ? a.prefix_stride : prefix_rows;
  const T* prefix_k = reinterpret_cast<const T*>(a.prefix) +
                      std::size_t(kv_h) * p_stride * D;
  const T* prefix_v = reinterpret_cast<const T*>(a.prefix) +
                      std::size_t(a.kv_heads + kv_h) * p_stride * D;
  const T* k_base = reinterpret_cast<const T*>(a.k) + std::size_t(kv_h) * a.kv_head_stride;
  const T* v_base = reinterpret_cast<const T*>(a.v) + std::size_t(kv_h) * a.kv_head_stride;
  const bool bias_hot = (a.key_bias != nullptr && qg >= a.bias_row0 && qg < a.bias_row1);

  for (int kt = 0; kt < total_keys; kt += kTile) {
    for (int lin = tid; lin < kTile * D; lin += 256) {
      const int j = lin / D, d = lin - j * D;
      const int idx = kt + j;
      T kv = Conv<T>::from(0.f), vv = Conv<T>::from(0.f);
      if (idx < total_keys) {
        if (idx < prefix_rows) {
          kv = prefix_k[std::size_t(idx) * D + d];
          vv = prefix_v[std::size_t(idx) * D + d];
        } else {
          const int local = idx - prefix_rows;
          const std::size_t row = std::size_t(seg_begin + local);
          kv = k_base[row * a.kv_row_stride + d];
          vv = v_base[row * a.kv_row_stride + d];
        }
      }
      smem_k[j][d] = kv;
      smem_v[j][d] = vv;
    }
    __syncthreads();

    if (valid_q) {
      const int valid_count = min(kTile, total_keys - kt);
      float my_score = -INFINITY;
      for (int j = 0; j < valid_count; ++j) {
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < kIters; ++i) {
          const int d = lane + i * 32;
          if (d < D) dot = fmaf(qf[i], Conv<T>::load(smem_k[j][d]), dot);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffULL, dot, off);
        const int idx = kt + j;
        bool masked = false;
        if constexpr (IsCausal) {
          if (idx >= prefix_rows) {
            const int local = idx - prefix_rows;
            if (local > ql) masked = true;
          }
        }
        if (lane == j) {
          if (!masked) {
            float s = dot * inv_sqrt;
            if (bias_hot) s += a.key_bias[idx];
            my_score = s;
          }
        }
      }

      float block_max = my_score;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        block_max = fmaxf(block_max, __shfl_xor_sync(0xffffffffULL, block_max, off));
      if (block_max > -INFINITY) {
        const float new_m = fmaxf(m, block_max);
        const float alpha = (m > -INFINITY) ? expf(m - new_m) : 0.f;
        const float p = (my_score > -INFINITY) ? expf(my_score - new_m) : 0.f;
        float psum = p;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
          psum += __shfl_xor_sync(0xffffffffULL, psum, off);
#pragma unroll
        for (int i = 0; i < kIters; ++i) o[i] *= alpha;
        l = l * alpha + psum;
        m = new_m;
        for (int j = 0; j < valid_count; ++j) {
          const float pj = __shfl_sync(0xffffffffULL, p, j);
          if (pj == 0.f) continue;
#pragma unroll
          for (int i = 0; i < kIters; ++i) {
            const int d = lane + i * 32;
            if (d < D) o[i] = fmaf(pj, Conv<T>::load(smem_v[j][d]), o[i]);
          }
        }
      }
    }
    __syncthreads();
  }

  if (valid_q) {
    const float inv = l > 0.f ? (1.f / l) : 0.f;
    T* dst = reinterpret_cast<T*>(a.out) + std::size_t(qg) * (a.q_heads * D) + std::size_t(h) * D;
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      const int d = lane + i * 32;
      if (d < D) dst[d] = Conv<T>::from(o[i] * inv);
    }
  }
}

template <int D, class T>
void launch_for_dim(const Args& a, hipStream_t stream) {
  const bool has_rope = (a.rope != nullptr && a.rope_pairs > 0);
  const bool need_prepare = (a.norm != Norm::none) || has_rope || (a.kv_out != nullptr);
  if (need_prepare) {
    const int eff_kv_rows = a.kv_rows > 0 ? a.kv_rows : a.rows;
    const int total_heads = a.q_heads + a.kv_heads + (a.kv_out != nullptr ? a.kv_heads : 0);
    const int max_rows = std::max(a.rows, eff_kv_rows);
    const dim3 grid(unsigned(max_rows), unsigned((total_heads + 7) / 8));
    prepare_kernel<D, T><<<grid, 256, 0, stream>>>(a);
    CUDA_CHECK(hipGetLastError());
  }
  if (a.prepare_only) return;

  constexpr int kBq = 8;
  const int segs = (a.segments != nullptr && a.segment_count > 0) ? a.segment_count : 1;
  const int max_tiles = (a.rows + segs * (kBq - 1)) / kBq;
  if (max_tiles <= 0) return;
  const dim3 grid(unsigned(max_tiles), unsigned(a.q_heads));
  if (a.mask == Mask::causal)
    attend_kernel<D, T, true><<<grid, 256, 0, stream>>>(a);
  else
    attend_kernel<D, T, false><<<grid, 256, 0, stream>>>(a);
  CUDA_CHECK(hipGetLastError());
}

template <class T>
void dispatch_dtype(const Args& args, hipStream_t stream) {
  switch (args.head_dim) {
    case 64: return launch_for_dim<64, T>(args, stream);
    case 72: return launch_for_dim<72, T>(args, stream);
    case 128: return launch_for_dim<128, T>(args, stream);
    case 256: return launch_for_dim<256, T>(args, stream);
  }
  throw std::runtime_error("flash::attend: unsupported head_dim " + std::to_string(args.head_dim));
}

}  // namespace

void attend(const Args& args, hipStream_t stream) {
  if (args.rows <= 0) return;
  TELA_CHECK(args.q && args.k && args.v, "flash::attend: null q, k or v pointer");
  TELA_CHECK(args.out || args.prepare_only, "flash::attend: null out pointer without prepare_only");
  TELA_CHECK(args.prefix_rows >= 0 && (args.prefix_rows == 0 || args.prefix),
             "flash::attend: prefix_rows " + std::to_string(args.prefix_rows) + " without a prefix pointer");
  TELA_CHECK(args.prefix_stride == 0 || args.prefix_stride >= args.prefix_rows,
             "flash::attend: prefix_stride " + std::to_string(args.prefix_stride) + " below prefix_rows " +
                 std::to_string(args.prefix_rows));
  TELA_CHECK(!args.key_bias || args.segment_count <= 1,
             "flash::attend: key_bias indexes one segment's keys, got segment_count " +
                 std::to_string(args.segment_count));
  TELA_CHECK(!args.key_bias || (args.bias_row0 >= 0 && args.bias_row1 <= args.rows),
             "flash::attend: bias rows [" + std::to_string(args.bias_row0) + ", " + std::to_string(args.bias_row1) +
                 ") outside [0, " + std::to_string(args.rows) + ")");
  TELA_CHECK(args.q_heads > 0 && args.kv_heads > 0 && args.q_heads % args.kv_heads == 0,
             "flash::attend: invalid q_heads/kv_heads (" + std::to_string(args.q_heads) + "/" +
                 std::to_string(args.kv_heads) + ")");
  TELA_CHECK(!args.rope || (args.rope_pairs >= 0 && 2 * args.rope_pairs <= args.head_dim),
             "flash::attend: invalid rope_pairs " + std::to_string(args.rope_pairs));
  TELA_CHECK(args.norm != Norm::rms_weight || (args.q_norm && args.k_norm),
             "flash::attend: Norm::rms_weight requires q_norm and k_norm");
  TELA_CHECK(args.kv_rows >= 0, "flash::attend: negative kv_rows");
  TELA_CHECK(args.kv_row_stride >= 0 && args.kv_head_stride >= 0, "flash::attend: negative kv stride");
  Args normalized = args;
  if (normalized.kv_rows <= 0) normalized.kv_rows = normalized.rows;
  if (normalized.kv_row_stride <= 0) normalized.kv_row_stride = normalized.row_stride;
  if (normalized.kv_head_stride <= 0) normalized.kv_head_stride = normalized.head_stride;
  const bool has_rope = (normalized.rope != nullptr && normalized.rope_pairs > 0);
  TELA_CHECK(!(has_rope && normalized.kv_rows != normalized.rows),
             "flash::attend: fused RoPE requires kv_rows == rows");
  TELA_CHECK(!(normalized.segments != nullptr && normalized.kv_rows != normalized.rows),
             "flash::attend: segmented attention requires kv_rows == rows");

  if (normalized.dtype == Dtype::fp16) dispatch_dtype<__half>(normalized, stream);
  else if (normalized.dtype == Dtype::fp32) dispatch_dtype<float>(normalized, stream);
  else dispatch_dtype<__hip_bfloat16>(normalized, stream);
}

}  // namespace tela::flash
