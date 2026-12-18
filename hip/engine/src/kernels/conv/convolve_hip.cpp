// RiverFlash HIP 3D convolution (NDHWC) used by the H3 video VAE encoder.
// Implements the upstream tela::conv weight preparation (FP16, INT8, INT8
// ConvRot/Hadamard) and the forward pass via im2col + hipBLAS GEMM with an
// epilogue for bias / residual / dequantisation. FP16 uses FP32 accumulation.
#include "hip/hip_runtime.h"
#include "kernels/conv/conv.h"

#include "core/check.h"
#include "core/math.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace tela::conv {
namespace {

constexpr int kThreads = 256;

template <Format format>
__global__ void __launch_bounds__(256)
prepare_weight_kernel(const __half* w, const __half* bias, int c, int t_all, int t_begin, Weight out) {
  using Element = std::conditional_t<format == Format::int8, std::int8_t, __half>;
  const int k = int(blockIdx.x), r = out.r, s = out.s, c_padded = out.c;
  const std::size_t taps = std::size_t(out.t) * r * s, per_channel = taps * c_padded;
  const std::size_t source_channel = std::size_t(k) * c;
  float scale = 1.f;
  if constexpr (format == Format::int8) {
    __shared__ float peak[32];
    float largest = 0.f;
    for (std::size_t i = threadIdx.x; i < taps * c; i += blockDim.x) {
      const std::size_t tap = i / c, channel = i % c;
      largest = fmaxf(largest, fabsf(__half2float(w[((source_channel + channel) * t_all + t_begin) * r * s + tap])));
    }
    for (int offset = 16; offset > 0; offset /= 2)
      largest = fmaxf(largest, __shfl_xor_sync(0xffffffffULL, largest, offset));
    if (threadIdx.x % 32 == 0) peak[threadIdx.x / 32] = largest;
    __syncthreads();
    largest = 0.f;
    for (int i = 0; i < int(blockDim.x / 32); ++i) largest = fmaxf(largest, peak[i]);
    scale = largest / 127.f;
    if (threadIdx.x == 0) out.scale[k] = scale;
  }
  if (threadIdx.x == 0) out.bias[k] = bias ? __half2float(bias[k]) : 0.f;
  for (std::size_t i = threadIdx.x; i < per_channel; i += blockDim.x) {
    const std::size_t tap = i / c_padded, channel = i % c_padded;
    float value = 0.f;
    if (channel < std::size_t(c)) value = __half2float(w[((source_channel + channel) * t_all + t_begin) * r * s + tap]);
    Element* code = static_cast<Element*>(out.codes) + std::size_t(k) * per_channel + i;
    if constexpr (format == Format::int8)
      *code = scale > 0.f ? std::int8_t(fminf(127.f, fmaxf(-127.f, rintf(value / scale)))) : std::int8_t(0);
    else
      *code = __float2half_rn(value);
  }
}

__global__ void __launch_bounds__(256)
prepare_weight_rot_kernel(const __half* w, const __half* bias, int c, int t_all, int t_begin, Weight out) {
  __shared__ float buf[256];
  __shared__ float peak[8];
  __shared__ float s_scale;
  const int k = int(blockIdx.x), r = out.r, s = out.s, tid = int(threadIdx.x);
  const int block_c = c < 256 ? c : 256;
  const std::size_t taps = std::size_t(out.t) * r * s, per_channel = taps * c;
  const std::size_t source_channel = std::size_t(k) * c;
  const float inv_sqrt = rsqrtf(float(block_c));

  auto fwht_block = [&](std::size_t tap, int c0) {
    if (tid < block_c) buf[tid] = __half2float(w[((source_channel + c0 + tid) * t_all + t_begin) * r * s + tap]);
    __syncthreads();
    for (int stride = 1; stride < block_c; stride <<= 1) {
      if (tid < block_c / 2) {
        const int i = (tid / stride) * (2 * stride) + (tid % stride);
        const float a = buf[i], b = buf[i + stride];
        buf[i] = a + b;
        buf[i + stride] = a - b;
      }
      __syncthreads();
    }
  };

  float largest = 0.f;
  for (std::size_t tap = 0; tap < taps; ++tap) {
    for (int c0 = 0; c0 < c; c0 += block_c) {
      fwht_block(tap, c0);
      if (tid < block_c) largest = fmaxf(largest, fabsf(buf[tid] * inv_sqrt));
      __syncthreads();
    }
  }
  for (int offset = 16; offset > 0; offset /= 2)
    largest = fmaxf(largest, __shfl_xor_sync(0xffffffffULL, largest, offset));
  if (tid % 32 == 0) peak[tid / 32] = largest;
  __syncthreads();
  if (tid == 0) {
    largest = 0.f;
    for (int i = 0; i < int(blockDim.x / 32); ++i) largest = fmaxf(largest, peak[i]);
    s_scale = largest / 127.f;
    out.scale[k] = s_scale;
    out.bias[k] = bias ? __half2float(bias[k]) : 0.f;
  }
  __syncthreads();
  const float scale = s_scale;
  std::int8_t* codes = static_cast<std::int8_t*>(out.codes) + std::size_t(k) * per_channel;
  for (std::size_t tap = 0; tap < taps; ++tap) {
    for (int c0 = 0; c0 < c; c0 += block_c) {
      fwht_block(tap, c0);
      if (tid < block_c) {
        const float value = buf[tid] * inv_sqrt;
        codes[tap * c + c0 + tid] =
            scale > 0.f ? std::int8_t(fminf(127.f, fmaxf(-127.f, rintf(value / scale)))) : std::int8_t(0);
      }
      __syncthreads();
    }
  }
}

constexpr bool is_int8_format(Format format) { return format == Format::int8 || format == Format::int8_rot; }

struct BlasHandle {
  hipblasHandle_t h = nullptr;
  BlasHandle() {
    if (hipblasCreate(&h) != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error("convolve: hipblasCreate failed");
    (void)hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST);
  }
  ~BlasHandle() {
    if (h) (void)hipblasDestroy(h);
  }
};

hipblasHandle_t blas_handle() {
  static thread_local BlasHandle h;
  return h.h;
}

void check_blas(hipblasStatus_t st, const char* what) {
  if (st != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string("convolve: ") + what + " failed with hipBLAS status " + std::to_string(int(st)));
}

// Cached device scratch for im2col and GEMM output. Never shrinks; grows with
// synchronization only when a larger convolution appears.
struct Scratch {
  void* ptr = nullptr;
  std::size_t bytes = 0;
  void* ensure(std::size_t want, hipStream_t stream) {
    if (want <= bytes) return ptr;
    if (ptr) {
      CUDA_CHECK(hipStreamSynchronize(stream));
      CUDA_CHECK(hipFree(ptr));
      ptr = nullptr;
      bytes = 0;
    }
    CUDA_CHECK(hipMalloc(&ptr, want));
    bytes = want;
    return ptr;
  }
};
thread_local Scratch scratch;

template <class Elem>
__global__ void __launch_bounds__(kThreads)
im2col_kernel(const Elem* __restrict__ src, Elem* __restrict__ dst, int row_start, int rows_chunk, int d, int h, int w,
              int c, int z, int p, int q, int wt, int wr, int ws, int st, int shw) {
  const int local = int(blockIdx.x);
  if (local >= rows_chunk) return;
  const int row = row_start + local;
  const int per_item = z * p * q;
  const int b = row / per_item;
  int rem = row - b * per_item;
  const int oz = rem / (p * q);
  rem -= oz * (p * q);
  const int oy = rem / q;
  const int ox = rem - oy * q;
  const int taps = wt * wr * ws;
  const std::size_t K = std::size_t(taps) * c;
  Elem* out = dst + std::size_t(local) * K;
  for (std::size_t k = threadIdx.x; k < K; k += blockDim.x) {
    const int ci = int(k % std::size_t(c));
    const int tap = int(k / std::size_t(c));
    const int ks = tap % ws;
    const int t2 = tap / ws;
    const int kr = t2 % wr;
    const int kt = t2 / wr;
    const int iz = oz * st + kt;
    const int iy = oy * shw + kr;
    const int ix = ox * shw + ks;
    const std::size_t src_idx = (((std::size_t(b) * d + iz) * h + iy) * w + ix) * c + ci;
    out[k] = src[src_idx];
  }
}

template <class CElem>
__global__ void __launch_bounds__(kThreads)
epilogue_kernel(const CElem* __restrict__ gemm, const float* __restrict__ x_scale,
                const float* __restrict__ w_scale, const float* __restrict__ bias,
                const __half* __restrict__ residual, __half* __restrict__ y, int row_start, int rows_chunk, int n,
                int rows_per_item, bool is_int8) {
  const std::size_t total = std::size_t(rows_chunk) * std::size_t(n);
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += std::size_t(gridDim.x) * blockDim.x) {
    const int local = int(idx / std::size_t(n));
    const int col = int(idx - std::size_t(local) * n);
    const int row = row_start + local;
    const float acc = static_cast<float>(gemm[std::size_t(local) * n + col]);
    float v = acc;
    if (is_int8) v = v * x_scale[row / rows_per_item] * w_scale[col];
    if (bias) v += bias[col];
    const std::size_t out_idx = std::size_t(row) * n + col;
    if (residual) v += __half2float(residual[out_idx]);
    y[out_idx] = __float2half_rn(v);
  }
}

}  // namespace

std::size_t weight_bytes(Format format, int k, int t, int r, int s, int c) {
  const bool is_int8 = is_int8_format(format);
  const std::size_t codes = std::size_t(k) * t * r * s * c * (is_int8 ? 1 : 2);
  const std::size_t vector = round_up(std::size_t(k) * sizeof(float), 16);
  return round_up(codes, 16) + (is_int8 ? vector : 0) + vector;
}

Weight weight_at(Format format, void* memory, int k, int t, int r, int s, int c) {
  const bool is_int8 = is_int8_format(format);
  const std::size_t codes = round_up(std::size_t(k) * t * r * s * c * (is_int8 ? 1 : 2), 16);
  const std::size_t vector = round_up(std::size_t(k) * sizeof(float), 16);
  auto* base = static_cast<std::byte*>(memory);
  Weight w{.codes = base, .scale = nullptr, .bias = nullptr, .k = k, .t = t, .r = r, .s = s, .c = c};
  if (is_int8) {
    w.scale = reinterpret_cast<float*>(base + codes);
    w.bias = reinterpret_cast<float*>(base + codes + vector);
  } else {
    w.bias = reinterpret_cast<float*>(base + codes);
  }
  return w;
}

void prepare_weight(Format format, const __half* w, const __half* bias, int k, int c, int t, int r, int s, int t_begin,
                    const Weight& out, hipStream_t stream) {
  TELA_CHECK(t_begin >= 0 && t_begin < t && out.k == k && out.r == r && out.s == s && out.t == t - t_begin && out.c >= c,
             "prepare_weight: the output weight's extents do not match the stored weight");
  const bool rot_ok = (c >= 16 && c <= 256 && (c & (c - 1)) == 0) || (c > 256 && c % 256 == 0);
  TELA_CHECK(format != Format::int8_rot || (out.c == c && rot_ok),
             "prepare_weight: int8_rot requires power-of-2 channels in [16, 256] or multiple of 256");
  if (k <= 0) return;
  if (format == Format::int8_rot)
    prepare_weight_rot_kernel<<<k, 256, 0, stream>>>(w, bias, c, t, t_begin, out);
  else if (format == Format::int8)
    prepare_weight_kernel<Format::int8><<<k, 256, 0, stream>>>(w, bias, c, t, t_begin, out);
  else
    prepare_weight_kernel<Format::fp16><<<k, 256, 0, stream>>>(w, bias, c, t, t_begin, out);
  CUDA_CHECK(hipGetLastError());
}

void convolve(Path path, Format format, const Input& x, const Weight& w, int stride_t, int stride_hw,
              const __half* residual, __half* y, hipStream_t stream) {
  TELA_CHECK(path == Path::base || path == Path::fast, "convolve: unsupported path " + std::to_string(int(path)));
  const Shape in = x.shape;
  TELA_CHECK(in.c == w.c, "convolve: input channels do not match weight channels");
  TELA_CHECK(stride_t > 0 && stride_hw > 0 && in.d >= w.t && in.h >= w.r && in.w >= w.s,
             "convolve: invalid stride or spatial extent smaller than filter");
  if (is_int8_format(format)) TELA_CHECK(x.scale && w.scale, "convolve: int8 requires x.scale and w.scale");
  const int z = (in.d - w.t) / stride_t + 1, p = (in.h - w.r) / stride_hw + 1,
            q = (in.w - w.s) / stride_hw + 1;
  if (in.n <= 0 || z <= 0 || p <= 0 || q <= 0 || w.k <= 0) return;

  const int n = w.k;
  const int rows = in.n * z * p * q;
  const int rows_per_item = z * p * q;
  const int K = w.t * w.r * w.s * w.c;
  const bool int8 = is_int8_format(format);
  const std::size_t a_elem = int8 ? 1 : 2;
  const std::size_t c_elem = int8 ? 4 : 4;
  const std::size_t per_row = std::size_t(K) * a_elem + std::size_t(n) * c_elem;
  const std::size_t kMaxScratch = std::size_t(256) << 20;
  int max_chunk = int(std::max<std::size_t>(1, std::min<std::size_t>(std::size_t(rows), kMaxScratch / std::max<std::size_t>(1, per_row))));
  max_chunk = std::max(1, max_chunk);

  hipblasHandle_t h = blas_handle();
  check_blas(hipblasSetStream(h, stream), "hipblasSetStream");

  for (int row0 = 0; row0 < rows; row0 += max_chunk) {
    const int chunk = std::min(max_chunk, rows - row0);
    const std::size_t a_bytes = round_up(std::size_t(chunk) * K * a_elem, std::size_t(256));
    const std::size_t c_bytes = round_up(std::size_t(chunk) * n * c_elem, std::size_t(256));
    std::byte* mem = static_cast<std::byte*>(scratch.ensure(a_bytes + c_bytes, stream));
    void* a_dev = mem;
    void* c_dev = mem + a_bytes;

    if (int8) {
      im2col_kernel<std::int8_t><<<chunk, kThreads, 0, stream>>>(
          static_cast<const std::int8_t*>(x.codes), static_cast<std::int8_t*>(a_dev), row0, chunk, in.d, in.h, in.w,
          in.c, z, p, q, w.t, w.r, w.s, stride_t, stride_hw);
    } else {
      im2col_kernel<__half><<<chunk, kThreads, 0, stream>>>(
          static_cast<const __half*>(x.codes), static_cast<__half*>(a_dev), row0, chunk, in.d, in.h, in.w, in.c, z, p,
          q, w.t, w.r, w.s, stride_t, stride_hw);
    }
    CUDA_CHECK(hipGetLastError());

    // Column-major GEMM: C^T (n x chunk) = B_w (n x K) * A_im2col^T (K x chunk).
    if (int8) {
      std::int32_t alpha = 1, beta = 0;
      check_blas(hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, n, chunk, K, &alpha, w.codes, HIP_R_8I, K, a_dev,
                               HIP_R_8I, K, &beta, c_dev, HIP_R_32I, n, HIPBLAS_COMPUTE_32I, HIPBLAS_GEMM_DEFAULT),
                 "hipblasGemmEx(int8)");
    } else {
      float alpha = 1.f, beta = 0.f;
      check_blas(hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, n, chunk, K, &alpha, w.codes, HIP_R_16F, K, a_dev,
                               HIP_R_16F, K, &beta, c_dev, HIP_R_32F, n, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT),
                 "hipblasGemmEx(fp16)");
    }

    const int threads = 256;
    const std::size_t total = std::size_t(chunk) * n;
    const int blocks = int(std::min<std::size_t>(std::size_t(65535), (total + threads - 1) / threads));
    if (int8) {
      epilogue_kernel<std::int32_t><<<blocks, threads, 0, stream>>>(
          static_cast<const std::int32_t*>(c_dev), x.scale, w.scale, w.bias, residual, y, row0, chunk, n,
          rows_per_item, true);
    } else {
      epilogue_kernel<float><<<blocks, threads, 0, stream>>>(
          static_cast<const float*>(c_dev), nullptr, nullptr, w.bias, residual, y, row0, chunk, n, rows_per_item,
          false);
    }
    CUDA_CHECK(hipGetLastError());
  }
}

}  // namespace tela::conv
