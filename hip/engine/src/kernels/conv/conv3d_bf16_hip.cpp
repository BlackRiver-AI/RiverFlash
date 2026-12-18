// RiverFlash HIP BF16 3D convolution used by RelayVSR (DiT lq_proj conv2 and
// Flash VAE lr_encoder convs). Implemented with HIP im2col plus the native
// bf16 GEMM path (rocWMMA/hipBLAS) and a float-bias/residual epilogue. This
// replaces the former fail-fast stub. This port covers the kt=1 spatial conv
// used by RelayVSR; the upstream CUDA implicit-GEMM source remains under
// native/ as reference and kt=3 (H3 latent upscaler) still fails explicitly.
#include "hip/hip_runtime.h"
#include "kernels/conv/conv3d_bf16.h"

#include "core/check.h"
#include "kernels/common/launch.cuh"
#include "kernels/linear/blas.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace tela::conv {
namespace {

constexpr int kThreads = 256;

__global__ void im2col_2d_kernel(const __hip_bfloat16* __restrict__ src, __hip_bfloat16* __restrict__ col, int h_in,
                                 int w_in, int channels, int stride, int pad_top, int pad_left, int h_out, int w_out) {
  const std::size_t row_width = std::size_t(9) * channels;
  const std::size_t total = std::size_t(h_out) * w_out * row_width;
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += std::size_t(gridDim.x) * blockDim.x) {
    const int c = int(idx % channels);
    std::size_t rem = idx / channels;
    const int tap = int(rem % 9);
    rem /= 9;
    const int ow = int(rem % w_out);
    const int oh = int(rem / w_out);
    const int kh = tap / 3, kw = tap - kh * 3;
    const int ih = oh * stride + kh - pad_top;
    const int iw = ow * stride + kw - pad_left;
    col[idx] = (ih >= 0 && ih < h_in && iw >= 0 && iw < w_in)
                   ? src[(std::size_t(ih) * w_in + iw) * channels + c]
                   : __float2bfloat16_rn(0.f);
  }
}

__global__ void im2col_3d_kernel(const __hip_bfloat16* __restrict__ x, const __hip_bfloat16* __restrict__ cache,
                                 __hip_bfloat16* __restrict__ col, int row_start, int rows_chunk, int frames_out,
                                 int frames_in, int c_len, int h_in, int w_in, int channels, int kt, int stride_t,
                                 int eff_pad_t, bool replicate_first_frame, bool nearest_up_2x, int stride,
                                 int pad_top, int pad_left, int h_out, int w_out) {
  const std::size_t taps = std::size_t(kt) * 9;
  const std::size_t row_width = taps * channels;
  const std::size_t hw_out = std::size_t(h_out) * w_out;
  const std::size_t total = std::size_t(rows_chunk) * row_width;
  for (std::size_t local = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; local < total;
       local += std::size_t(gridDim.x) * blockDim.x) {
    const int c = int(local % channels);
    std::size_t rem = local / channels;
    const int spatial_tap = int(rem % 9);
    rem /= 9;
    const int dt = int(rem % kt);
    rem /= kt;
    const int ow = int(rem % w_out);
    rem /= w_out;
    const int oh = int(rem % h_out);
    const int local_frame_row = int(rem / h_out);
    const int out_index = row_start + int(local / row_width);
    const int to = out_index / int(hw_out);

    const int kh = spatial_tap / 3, kw = spatial_tap - kh * 3;
    int ih, iw;
    if (nearest_up_2x) {
      const int src_y = (oh - 1) + kh;
      const int src_x = (ow - 1) + kw;
      if (src_y < 0 || src_y >= h_in * 2 || src_x < 0 || src_x >= w_in * 2) {
        col[local] = __float2bfloat16_rn(0.f);
        continue;
      }
      ih = src_y >> 1;
      iw = src_x >> 1;
    } else {
      ih = oh * stride + kh - pad_top;
      iw = ow * stride + kw - pad_left;
    }
    if (ih < 0 || ih >= h_in || iw < 0 || iw >= w_in) {
      col[local] = __float2bfloat16_rn(0.f);
      continue;
    }
    const int src_t = to * stride_t - eff_pad_t + dt;
    const std::size_t in_frame = std::size_t(h_in) * w_in * channels;
    const __hip_bfloat16* fptr = nullptr;
    if (src_t >= 0 && src_t < frames_in) fptr = x + std::size_t(src_t) * in_frame;
    else if (src_t < 0 && src_t + c_len >= 0 && cache != nullptr) fptr = cache + std::size_t(src_t + c_len) * in_frame;
    else if (src_t >= frames_in && replicate_first_frame) fptr = x + std::size_t(frames_in - 1) * in_frame;
    else if (src_t < 0 && replicate_first_frame) fptr = x;
    col[local] = fptr ? fptr[(std::size_t(ih) * w_in + iw) * channels + c] : __float2bfloat16_rn(0.f);
    (void)local_frame_row;
  }
}

__global__ void conv_epilogue_kernel(__hip_bfloat16* __restrict__ out, const float* __restrict__ bias,
                                     const __hip_bfloat16* __restrict__ residual, std::size_t total, int c_out) {
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += std::size_t(gridDim.x) * blockDim.x) {
    float v = __bfloat162float(out[idx]);
    if (bias) v += bias[idx % std::size_t(c_out)];
    if (residual) v += __bfloat162float(residual[idx]);
    out[idx] = __float2bfloat16_rn(v);
  }
}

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

}  // namespace

bool supports_bf16_3d(int c_in, int c_out) noexcept {
  return c_in > 0 && c_out > 0 && (c_in % 16 == 0);
}

void conv3d_bf16(const Conv3dParams& p, hipStream_t stream) {
  TELA_CHECK(p.x != nullptr && p.weight != nullptr && p.out != nullptr && p.x != p.out, "conv3d_bf16: invalid pointer");
  TELA_CHECK(p.frames > 0 && p.h_in > 0 && p.w_in > 0 && p.h_out > 0 && p.w_out > 0 && p.c_in > 0 && p.c_out > 0 &&
                 p.stride > 0 && p.c_len >= 0,
             "conv3d_bf16: invalid dimensions");
  TELA_CHECK(p.kt == 1 || p.kt == 3, "conv3d_bf16: kt must be 1 or 3");
  TELA_CHECK(p.stride_t == 1 || p.stride_t == 2, "conv3d_bf16: stride_t must be 1 or 2");
  const int eff_frames_in = (p.frames_in > 0) ? p.frames_in : p.frames;
  const int eff_pad_t = (p.pad_t >= 0) ? p.pad_t : (p.kt - 1);
  TELA_CHECK(eff_pad_t >= 0 && p.c_len <= eff_pad_t, "conv3d_bf16: invalid pad_t or c_len > pad_t");
  TELA_CHECK(p.pad_t_back >= 0, "conv3d_bf16: pad_t_back must be non-negative");
  TELA_CHECK((p.frames - 1) * p.stride_t - eff_pad_t + (p.kt - 1) < eff_frames_in + p.pad_t_back,
             "conv3d_bf16: temporal receptive field exceeds frames_in + pad_t_back");
  TELA_CHECK((p.c_in % 16 == 0), "conv3d_bf16: c_in must be a multiple of 16");
  if (p.c_len > 0) TELA_CHECK(p.cache != nullptr, "conv3d_bf16: c_len > 0 requires non-null cache");
  if (p.nearest_up_2x) {
    TELA_CHECK(p.stride == 1 && p.pad_top == 1 && p.pad_left == 1 && p.h_out == p.h_in * 2 && p.w_out == p.w_in * 2,
               "conv3d_bf16: nearest_up_2x requires stride=1, pad=1, and 2x spatial output");
  }
  const int K = p.kt * 9 * p.c_in;
  const int rows = p.frames * p.h_out * p.w_out;
  const std::size_t col_bytes = std::size_t(rows) * K * sizeof(__hip_bfloat16);
  // Upstream weight layout is [kt][c_out][kh][kw][c_in]; for kt=1 this is [c_out][K],
  // which is exactly the bf16 GEMM's [N,K] row-major weight layout.
  TELA_CHECK(p.kt == 1, "conv3d_bf16: kt=3 layout is not wired in the HIP conv path");
  auto* col = static_cast<__hip_bfloat16*>(scratch.ensure(col_bytes, stream));
  const int blocks = static_cast<int>(std::min<std::size_t>(65535, (std::size_t(rows) * K + kThreads - 1) / kThreads));
  im2col_3d_kernel<<<blocks, kThreads, 0, stream>>>(
      p.x, p.cache, col, 0, rows, p.frames, eff_frames_in, p.c_len, p.h_in, p.w_in, p.c_in, p.kt, p.stride_t,
      eff_pad_t, p.replicate_first_frame, p.nearest_up_2x, p.stride, p.pad_top, p.pad_left, p.h_out, p.w_out);
  CUDA_CHECK(hipGetLastError());
  const tela::linear::DenseGemm gemm{
      .w = p.weight, .x = col, .y = p.out, .bias = nullptr,
      .m = rows, .n = p.c_out, .k = K,
      .ab_type = HIP_R_16BF, .cd_type = HIP_R_16BF, .compute = HIPBLAS_COMPUTE_32F,
      .ldx = K, .stride_x = 0, .ldy = p.c_out, .stride_y = 0, .batches = 1, .alpha = 1.f, .beta = 0.f,
      .min_align = 16, .workspace = nullptr, .workspace_bytes = 0, .ldw = K, .stride_w = 0,
      .trans_w = true, .trans_x = false,
  };
  tela::linear::dense_gemm(gemm, stream);
  if (p.bias || p.residual) {
    const std::size_t total = std::size_t(rows) * p.c_out;
    const int epi_blocks = static_cast<int>(std::min<std::size_t>(65535, (total + kThreads - 1) / kThreads));
    conv_epilogue_kernel<<<epi_blocks, kThreads, 0, stream>>>(p.out, p.bias, p.residual, total, p.c_out);
    CUDA_CHECK(hipGetLastError());
  }
}

void im2col_2d(const __hip_bfloat16* src, __hip_bfloat16* col, int h_in, int w_in, int channels, int stride,
               int pad_top, int pad_left, int h_out, int w_out, hipStream_t stream) {
  TELA_CHECK(src != nullptr && col != nullptr && h_in > 0 && w_in > 0 && channels > 0 && stride > 0 && h_out > 0 &&
                 w_out > 0,
             "im2col_2d: invalid args");
  const std::size_t total = std::size_t(h_out) * w_out * 9 * channels;
  const int blocks = static_cast<int>(std::min<std::size_t>(65535, (total + kThreads - 1) / kThreads));
  im2col_2d_kernel<<<blocks, kThreads, 0, stream>>>(src, col, h_in, w_in, channels, stride, pad_top, pad_left, h_out,
                                                    w_out);
  CUDA_CHECK(hipGetLastError());
}

void im2col_3d(const __hip_bfloat16* x, const __hip_bfloat16* cache, __hip_bfloat16* col, int frames_out,
               int frames_in, int c_len, int h_in, int w_in, int channels, int kt, int stride_t, int pad_t,
               bool replicate_first_frame, int stride, int pad_top, int pad_left, int h_out, int w_out,
               hipStream_t stream) {
  TELA_CHECK(x != nullptr && col != nullptr && frames_out > 0 && frames_in > 0 && c_len >= 0 && h_in > 0 &&
                 w_in > 0 && channels > 0 && (kt == 1 || kt == 3) && (stride_t == 1 || stride_t == 2) && stride > 0 &&
                 h_out > 0 && w_out > 0,
             "im2col_3d: invalid args");
  const int eff_pad_t = (pad_t >= 0) ? pad_t : (kt - 1);
  const int rows = frames_out * h_out * w_out;
  const std::size_t total = std::size_t(rows) * kt * 9 * channels;
  const int blocks = static_cast<int>(std::min<std::size_t>(65535, (total + kThreads - 1) / kThreads));
  im2col_3d_kernel<<<blocks, kThreads, 0, stream>>>(
      x, cache, col, 0, rows, frames_out, frames_in, c_len, h_in, w_in, channels, kt, stride_t, eff_pad_t,
      replicate_first_frame, false, stride, pad_top, pad_left, h_out, w_out);
  CUDA_CHECK(hipGetLastError());
}

}  // namespace tela::conv
