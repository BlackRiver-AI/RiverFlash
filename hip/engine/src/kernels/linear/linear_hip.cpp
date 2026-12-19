// RiverFlash HIP implementation of tela::linear for gfx1151.
// INT8 uses the H3 ConvRot (256-point 2D Walsh-Hadamard, per-row scale);
// BF16 uses native gfx1151 WMMA. INT4/W4A8/NVFP4 are P1/P2 and fail fast.
#include "kernels/linear/linear.h"

#include "backend.h"
#include "core/check.h"
#include "kernels/norm/norm.h"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace tela::linear {
namespace {

std::size_t round_up(std::size_t x, std::size_t a) { return (x + a - 1) / a * a; }

// The upstream engine spells bf16 __hip_bfloat16 (hip_bf16.h); rocWMMA/hipbfloat16
// spells it hip_bfloat16. Both are 2-byte bf16 with identical bit layout.
inline const hip_bfloat16* hb(const __hip_bfloat16* p) { return reinterpret_cast<const hip_bfloat16*>(p); }
inline hip_bfloat16* hb(__hip_bfloat16* p) { return reinterpret_cast<hip_bfloat16*>(p); }

[[noreturn]] void unsupported(const char* what) {
  throw std::runtime_error(std::string("RiverFlash HIP: ") + what + " is not implemented on gfx1151");
}

void require_convrot_cols(int cols, const char* what) {
  if (cols <= 0 || (cols % 256) != 0)
    throw std::invalid_argument(std::string(what) + ": INT8 ConvRot requires cols divisible by 256 (got " +
                                std::to_string(cols) + ")");
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __hip_bfloat16* __restrict__ dst, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __hip_bfloat16(src[i]);
}

__global__ void f16_to_bf16_kernel(const __half* __restrict__ src, __hip_bfloat16* __restrict__ dst, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __hip_bfloat16(__half2float(src[i]));
}

__global__ void bf16_to_f32_kernel(const __hip_bfloat16* __restrict__ src, float* __restrict__ dst, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __bfloat162float(src[i]);
}

void convert_f32_to_bf16(const float* src, __hip_bfloat16* dst, std::size_t n, hipStream_t stream) {
  if (!n) return;
  f32_to_bf16_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
  CUDA_CHECK(hipGetLastError());
}

void convert_f16_to_bf16(const __half* src, __hip_bfloat16* dst, std::size_t n, hipStream_t stream) {
  if (!n) return;
  f16_to_bf16_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
  CUDA_CHECK(hipGetLastError());
}

void convert_bf16_to_f32(const __hip_bfloat16* src, float* dst, std::size_t n, hipStream_t stream) {
  if (!n) return;
  bf16_to_f32_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
  CUDA_CHECK(hipGetLastError());
}

// Reusable scratch buffer to avoid a synchronous malloc/free on every call.
struct Scratch {
  void* ptr = nullptr;
  std::size_t bytes = 0;
  void* ensure(std::size_t want) {
    if (want <= bytes) return ptr;
    if (ptr) { CUDA_CHECK(hipStreamSynchronize(nullptr)); CUDA_CHECK(hipFree(ptr)); ptr = nullptr; bytes = 0; }
    CUDA_CHECK(hipMalloc(&ptr, want));
    bytes = want;
    return ptr;
  }
};
thread_local Scratch scratch;
thread_local Scratch scratch_aux;

template <class T>
T* scratch_for(std::size_t count, std::size_t elem) {
  return static_cast<T*>(scratch.ensure(count * elem));
}

template <class T>
T* scratch_aux_for(std::size_t count, std::size_t elem) {
  return static_cast<T*>(scratch_aux.ensure(count * elem));
}

thread_local Scratch scratch_i32;

hipblasHandle_t int8_handle() {
  static thread_local hipblasHandle_t h = nullptr;
  if (!h) {
    if (hipblasCreate(&h) != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error("hipblasCreate failed in linear_hip");
    (void)hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST);
  }
  return h;
}

__global__ void int8_dequant_epilogue_kernel(const std::int32_t* __restrict__ acc,
                                             const float* __restrict__ a_scale,
                                             const float* __restrict__ b_scale,
                                             const __hip_bfloat16* __restrict__ bias,
                                             __hip_bfloat16* __restrict__ y, int row0, int rows, int n) {
  const std::size_t total = std::size_t(rows) * std::size_t(n);
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += std::size_t(gridDim.x) * blockDim.x) {
    const int r = int(idx / std::size_t(n));
    const int c = int(idx - std::size_t(r) * std::size_t(n));
    float v = float(acc[idx]) * a_scale[row0 + r] * b_scale[c];
    if (bias) v += __bfloat162float(bias[c]);
    y[std::size_t(row0 + r) * n + c] = __float2bfloat16_rn(v);
  }
}

__global__ void int8_dequant_epilogue_f32_kernel(const std::int32_t* __restrict__ acc,
                                                 const float* __restrict__ a_scale,
                                                 const float* __restrict__ b_scale,
                                                 float* __restrict__ y, int row0, int rows, int n) {
  const std::size_t total = std::size_t(rows) * std::size_t(n);
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += std::size_t(gridDim.x) * blockDim.x) {
    const int r = int(idx / std::size_t(n));
    const int c = int(idx - std::size_t(r) * std::size_t(n));
    y[std::size_t(row0 + r) * n + c] = float(acc[idx]) * a_scale[row0 + r] * b_scale[c];
  }
}

}  // namespace

std::size_t weight_bytes(Format format, int rows, int cols) {
  switch (format) {
    case Format::int8: return round_up(std::size_t(rows) * cols, 256) + round_up(std::size_t(rows) * 4, 256);
    case Format::bf16: return std::size_t(rows) * cols * 2;
    case Format::int4: unsupported("linear::weight_bytes(int4)");
    case Format::nvfp4: unsupported("linear::weight_bytes(nvfp4)");
  }
  unsupported("linear::weight_bytes");
}

Weight slice_rows(const Weight& w, Format format, int row_begin, int count) {
  if (row_begin < 0 || count <= 0 || row_begin + count > w.rows || (row_begin % 128) != 0 || (count % 128) != 0)
    throw std::invalid_argument("linear::slice_rows: invalid row slice");
  Weight out = w;
  out.rows = count;
  if (w.bias) out.bias = w.bias + row_begin;
  if (w.codes) {
    const std::size_t row_bytes = format == Format::bf16 ? std::size_t(w.cols) * 2
                                 : format == Format::int8 ? std::size_t(w.cols)
                                 : 0;
    if (!row_bytes) unsupported("linear::slice_rows(format)");
    out.codes = static_cast<std::byte*>(w.codes) + std::size_t(row_begin) * row_bytes;
  }
  if (format == Format::int8 && w.scale) out.scale = w.scale + row_begin;
  return out;
}

std::size_t coded_bytes(Format format, Input input, int rows, int cols, Path path) {
  switch (format) {
    case Format::bf16: return input == Input::plain ? 0 : std::size_t(rows) * cols * 2;
    case Format::int8: return round_up(std::size_t(rows) * cols, 256) + round_up(std::size_t(rows) * 4, 256);
    case Format::int4: unsupported("linear::coded_bytes(int4)");
    case Format::nvfp4: unsupported("linear::coded_bytes(nvfp4)");
  }
  (void)path;
  unsupported("linear::coded_bytes");
}

Coded quantize(Format format, Path path, Input input, const __hip_bfloat16* x, int rows, int cols, void* memory,
               hipStream_t stream, const Weight* w) {
  (void)w;
  if (format == Format::bf16) return bf16::quantize(input, x, rows, cols, memory, stream);
  if (format == Format::int8 && path == Path::base)
    return int8::quantize(input, x, rows, cols, memory, stream);
  unsupported("linear::quantize(format/path)");
}

Coded quantize_norm(Format format, Path path, const Norm& norm, __hip_bfloat16* x, int begin, int rows, int cols,
                    void* memory, hipStream_t stream, const Weight* w, __hip_bfloat16* smooth_out) {
  (void)w; (void)smooth_out;
  if (format == Format::bf16)
    throw std::invalid_argument("bf16 rows have no fused norm: their plain input is a view of x, so norm::modulate writes it");
  if (format == Format::int8 && path == Path::base)
    return int8::quantize_norm(norm, x, begin, rows, cols, memory, stream);
  unsupported("linear::quantize_norm(format/path)");
}

void multiply(Format format, Path path, const Coded& x, const Weight& w, __hip_bfloat16* y, hipStream_t stream) {
  if (format == Format::bf16) { bf16::multiply(x, w, y, stream); return; }
  if (format == Format::int8 && path == Path::base) { int8::multiply(x, w, y, stream); return; }
  unsupported("linear::multiply(format/path)");
}

void multiply_gate(Format format, Path path, const Coded& x, const Weight& w, const Gate& gate, hipStream_t stream) {
  if (x.rows <= 0 || w.rows <= 0) return;
  auto* tmp = scratch_for<__hip_bfloat16>(std::size_t(x.rows) * w.rows, sizeof(__hip_bfloat16));
  multiply(format, path, x, w, tmp, stream);
  const int rows = x.rows, cols = w.rows;
  __hip_bfloat16* h = gate.h + std::size_t(gate.begin) * cols;
  norm::gate_broadcast(h, tmp, gate.table, rows, cols, stream, gate.stride, gate.ranges, gate.count, gate.begin,
                       gate.row_mod);
}

void multiply_swiglu(Format format, Path path, const Coded& x, const Weight& w, __hip_bfloat16* y,
                     hipStream_t stream) {
  if (w.rows % 2 != 0) throw std::invalid_argument("linear::multiply_swiglu: weight rows must be even");
  if (format == Format::int8 && path == Path::base) { int8::multiply_swiglu(x, w, y, stream); return; }
  if (format == Format::bf16) {
    auto* tmp = scratch_for<__hip_bfloat16>(std::size_t(x.rows) * w.rows, sizeof(__hip_bfloat16));
    bf16::multiply(x, w, tmp, stream);
    norm::swiglu(tmp, y, x.rows, w.rows / 2, stream);
    return;
  }
  unsupported("linear::multiply_swiglu(format/path)");
}

SwiGLUQuantGate swiglu_quant_gate(Format format, Path path, int group_size) {
  (void)group_size;
  if (format == Format::int8 && path == Path::base) return SwiGLUQuantGate::ready;
  return SwiGLUQuantGate::unsupported_format;
}

const char* swiglu_quant_gate_tag(SwiGLUQuantGate gate) {
  switch (gate) {
    case SwiGLUQuantGate::ready: return "ready";
    case SwiGLUQuantGate::old_arch: return "old_arch";
    case SwiGLUQuantGate::small_smem: return "small_smem";
    case SwiGLUQuantGate::unsupported_format: return "unsupported_format";
    case SwiGLUQuantGate::unknown: return "unknown";
  }
  return "unknown";
}

void quantize_weight(Format format, const float* w, std::optional<std::uint64_t> seed, const Weight& out,
                     hipStream_t stream) {
  if (format == Format::int8) { int8::quantize_weight(w, seed, out, stream); return; }
  if (format == Format::bf16) { bf16::quantize_weight(w, out, stream); return; }
  unsupported("linear::quantize_weight(format)");
}

void dequantize_weight(Format format, const Weight& w, float* out, hipStream_t stream) {
  if (format == Format::int8) { int8::dequantize_weight(w, out, stream); return; }
  if (format == Format::bf16) { bf16::dequantize_weight(w, out, stream); return; }
  unsupported("linear::dequantize_weight(format)");
}

namespace int8 {

std::size_t coded_bytes(Input, int rows, int cols) {
  return round_up(std::size_t(rows) * cols, 256) + round_up(std::size_t(rows) * 4, 256);
}

CodedBuf coded_at(void* memory, int rows, int cols) {
  auto* codes = static_cast<std::int8_t*>(memory);
  auto* scale = reinterpret_cast<float*>(codes + round_up(std::size_t(rows) * cols, 256));
  return {codes, scale, rows, cols};
}

Coded quantize(Input input, const __hip_bfloat16* x, int rows, int cols, void* memory, hipStream_t stream) {
  require_convrot_cols(cols, "int8::quantize");
  const CodedBuf out = coded_at(memory, rows, cols);
  if (rows <= 0) return out.view();
  if (input == Input::plain) {
    riverflash::hip::convrot_quantize_bf16(hb(x), out.codes, out.scale, rows, cols, stream);
    return out.view();
  }
  auto* act = scratch_for<__hip_bfloat16>(std::size_t(rows) * cols, sizeof(__hip_bfloat16));
  if (input == Input::swiglu) {
    norm::swiglu(x, act, rows, cols, stream);
  } else {
    CUDA_CHECK(hipMemcpyAsync(act, x, std::size_t(rows) * cols * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
    norm::gelu_tanh(act, std::size_t(rows) * cols, stream);
  }
  riverflash::hip::convrot_quantize_bf16(hb(act), out.codes, out.scale, rows, cols, stream);
  return out.view();
}

Coded quantize_norm(const Norm& norm, __hip_bfloat16* x, int begin, int rows, int cols, void* memory,
                    hipStream_t stream) {
  require_convrot_cols(cols, "int8::quantize_norm");
  const CodedBuf out = coded_at(memory, rows, cols);
  if (rows <= 0) return out.view();
  auto* tmp = scratch_for<__hip_bfloat16>(std::size_t(rows) * cols, sizeof(__hip_bfloat16));
  norm::ada_norm_slice(x, norm.residual ? norm.residual->y : nullptr,
                       norm.residual ? norm.residual->gate : nullptr, norm.weight, norm.eps, norm.shift,
                       norm.scale, norm.stride, norm.ranges, norm.count, begin, rows, cols, false, tmp, stream,
                       norm.row_mod);
  riverflash::hip::convrot_quantize_bf16(hb(tmp), out.codes, out.scale, rows, cols, stream);
  return out.view();
}

void multiply(const Coded& x, const Weight& w, __hip_bfloat16* y, hipStream_t stream) {
  if (x.rows <= 0 || w.rows <= 0) return;
  if (x.cols != w.cols)
    throw std::invalid_argument("int8::multiply: activation cols != weight cols");
  require_convrot_cols(x.cols, "int8::multiply");
  if (x.group_size != 0 || w.group_size != 0)
    unsupported("int8 groupwise multiply (ConvRot per-row expected)");
  const int m = x.rows, n = w.rows, k = x.cols;
  // Large-K, moderate-N ConvRot shapes (attn out_proj / mlp fc2) are faster
  // with the fused-epilogue tiled rocWMMA int8 kernel on gfx1151; wider-N
  // shapes keep hipBLAS.
  if (m >= 128 && (n % 128) == 0 && (k % 64) == 0 && n <= 8192 && k >= 8192) {
    riverflash::hip::i8_rowwise_gemm(static_cast<const std::int8_t*>(x.codes), x.scale,
                                     static_cast<const std::int8_t*>(w.codes), w.scale, hb(y), m, n, k, stream,
                                     hb(w.bias));
    CUDA_CHECK(hipGetLastError());
    return;
  }
  constexpr std::size_t kMaxTemp = std::size_t(256) << 20;
  int chunk = int(kMaxTemp / (std::size_t(n) * sizeof(std::int32_t)));
  if (chunk < 1) chunk = 1;
  if (chunk > m) chunk = m;
  hipblasHandle_t h = int8_handle();
  if (hipblasSetStream(h, stream) != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error("linear_hip: hipblasSetStream failed");
  std::int32_t alpha = 1, beta = 0;
  for (int r0 = 0; r0 < m; r0 += chunk) {
    const int rows = std::min(chunk, m - r0);
    auto* c_dev = static_cast<std::int32_t*>(scratch_i32.ensure(std::size_t(rows) * std::size_t(n) * sizeof(std::int32_t)));
    const std::int8_t* a_ptr = static_cast<const std::int8_t*>(x.codes) + std::size_t(r0) * k;
    const hipblasStatus_t st = hipblasGemmEx(
        h, HIPBLAS_OP_T, HIPBLAS_OP_N, n, rows, k, &alpha, w.codes, HIP_R_8I, k, a_ptr, HIP_R_8I, k, &beta, c_dev,
        HIP_R_32I, n, HIPBLAS_COMPUTE_32I, HIPBLAS_GEMM_DEFAULT);
    if (st != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error("linear_hip: hipblasGemmEx int8 failed with status " + std::to_string(int(st)));
    const std::size_t total = std::size_t(rows) * std::size_t(n);
    const int blocks = int(std::min<std::size_t>(std::size_t(65535), (total + 255) / 256));
    int8_dequant_epilogue_kernel<<<blocks, 256, 0, stream>>>(
        c_dev, x.scale, w.scale, w.bias, y, r0, rows, n);
    CUDA_CHECK(hipGetLastError());
  }
}

void multiply_f32(const Coded& x, const Weight& w, float* y, hipStream_t stream) {
  if (x.rows <= 0 || w.rows <= 0) return;
  if (x.cols != w.cols)
    throw std::invalid_argument("int8::multiply_f32: activation cols != weight cols");
  require_convrot_cols(x.cols, "int8::multiply_f32");
  if (x.group_size != 0 || w.group_size != 0)
    unsupported("int8 groupwise multiply_f32 (ConvRot per-row expected)");
  const int m = x.rows, n = w.rows, k = x.cols;
  constexpr std::size_t kMaxTemp = std::size_t(256) << 20;
  int chunk = int(kMaxTemp / (std::size_t(n) * sizeof(std::int32_t)));
  if (chunk < 1) chunk = 1;
  if (chunk > m) chunk = m;
  hipblasHandle_t h = int8_handle();
  if (hipblasSetStream(h, stream) != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error("linear_hip: hipblasSetStream failed");
  std::int32_t alpha = 1, beta = 0;
  for (int r0 = 0; r0 < m; r0 += chunk) {
    const int rows = std::min(chunk, m - r0);
    auto* c_dev = static_cast<std::int32_t*>(scratch_i32.ensure(std::size_t(rows) * std::size_t(n) * sizeof(std::int32_t)));
    const std::int8_t* a_ptr = static_cast<const std::int8_t*>(x.codes) + std::size_t(r0) * k;
    const hipblasStatus_t st = hipblasGemmEx(
        h, HIPBLAS_OP_T, HIPBLAS_OP_N, n, rows, k, &alpha, w.codes, HIP_R_8I, k, a_ptr, HIP_R_8I, k, &beta, c_dev,
        HIP_R_32I, n, HIPBLAS_COMPUTE_32I, HIPBLAS_GEMM_DEFAULT);
    if (st != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error("linear_hip: hipblasGemmEx int8 failed with status " + std::to_string(int(st)));
    const std::size_t total = std::size_t(rows) * std::size_t(n);
    const int blocks = int(std::min<std::size_t>(std::size_t(65535), (total + 255) / 256));
    int8_dequant_epilogue_f32_kernel<<<blocks, 256, 0, stream>>>(
        c_dev, x.scale, w.scale, y, r0, rows, n);
    CUDA_CHECK(hipGetLastError());
  }
}

void multiply_qkv_rope_d256_f16(const Coded&, const Weight&, const QkvRopeD256&, __half*, hipStream_t) {
  unsupported("int8::multiply_qkv_rope_d256_f16");
}

void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, hipStream_t stream) {
  ::tela::linear::multiply_gate(Format::int8, Path::base, x, w, gate, stream);
}

void multiply_swiglu(const Coded& x, const Weight& w, __hip_bfloat16* y, hipStream_t stream) {
  if (w.rows % 2 != 0) throw std::invalid_argument("int8::multiply_swiglu: weight rows must be even");
  auto* gate_up = scratch_for<__hip_bfloat16>(std::size_t(x.rows) * w.rows, sizeof(__hip_bfloat16));
  ::tela::linear::int8::multiply(x, w, gate_up, stream);
  norm::swiglu(gate_up, y, x.rows, w.rows / 2, stream);
}

std::size_t swiglu_quant_scratch_bytes(int rows, int h) {
  (void)rows; (void)h;
  return 0;
}

Coded multiply_swiglu_quantize(const Coded& x, const Weight& w, void* fc2_codes_mem, void* scratch_f32,
                               hipStream_t stream, __hip_bfloat16* act_out) {
  (void)scratch_f32;
  const int h = w.rows / 2;
  __hip_bfloat16* act = act_out ? act_out : scratch_aux_for<__hip_bfloat16>(std::size_t(x.rows) * h, sizeof(__hip_bfloat16));
  multiply_swiglu(x, w, act, stream);
  return quantize(Input::plain, act, x.rows, h, fc2_codes_mem, stream);
}

void quantize_weight(const float* w, std::optional<std::uint64_t> seed, const Weight& out, hipStream_t stream) {
  require_convrot_cols(out.cols, "int8::quantize_weight");
  const std::size_t n = std::size_t(out.rows) * out.cols;
  auto* tmp = scratch_for<__hip_bfloat16>(n, sizeof(__hip_bfloat16));
  convert_f32_to_bf16(w, tmp, n, stream);
  if (seed.has_value())
    riverflash::hip::convrot_quantize_bf16_stochastic(hb(tmp), static_cast<std::int8_t*>(out.codes), out.scale, out.rows,
                                                      out.cols, *seed, stream);
  else
    riverflash::hip::convrot_quantize_bf16(hb(tmp), static_cast<std::int8_t*>(out.codes), out.scale, out.rows,
                                           out.cols, stream);
}

void quantize_weight_f16(const __half* w, std::optional<std::uint64_t> seed, const Weight& out, hipStream_t stream) {
  require_convrot_cols(out.cols, "int8::quantize_weight_f16");
  const std::size_t n = std::size_t(out.rows) * out.cols;
  auto* tmp = scratch_for<__hip_bfloat16>(n, sizeof(__hip_bfloat16));
  convert_f16_to_bf16(w, tmp, n, stream);
  if (seed.has_value())
    riverflash::hip::convrot_quantize_bf16_stochastic(hb(tmp), static_cast<std::int8_t*>(out.codes), out.scale, out.rows,
                                                      out.cols, *seed, stream);
  else
    riverflash::hip::convrot_quantize_bf16(hb(tmp), static_cast<std::int8_t*>(out.codes), out.scale, out.rows,
                                           out.cols, stream);
}

void quantize_weight_bf16(const __hip_bfloat16* w, std::optional<std::uint64_t> seed, const Weight& out,
                          hipStream_t stream) {
  require_convrot_cols(out.cols, "int8::quantize_weight_bf16");
  if (seed.has_value())
    riverflash::hip::convrot_quantize_bf16_stochastic(hb(w), static_cast<std::int8_t*>(out.codes), out.scale, out.rows,
                                                      out.cols, *seed, stream);
  else
    riverflash::hip::convrot_quantize_bf16(hb(w), static_cast<std::int8_t*>(out.codes), out.scale, out.rows, out.cols,
                                           stream);
}

void dequantize_weight(const Weight& w, float* out, hipStream_t stream) {
  require_convrot_cols(w.cols, "int8::dequantize_weight");
  riverflash::hip::convrot_dequantize_f32(static_cast<const std::int8_t*>(w.codes), w.scale, out, w.rows, w.cols,
                                          stream);
}

}  // namespace int8

namespace bf16 {

std::size_t coded_bytes(Input input, int rows, int cols) {
  return input == Input::plain ? 0 : std::size_t(rows) * cols * sizeof(__hip_bfloat16);
}

Coded quantize(Input input, const __hip_bfloat16* x, int rows, int cols, void* memory, hipStream_t stream) {
  if (input == Input::plain) return {x, nullptr, rows, cols};
  auto* out = static_cast<__hip_bfloat16*>(memory);
  if (rows <= 0 || cols <= 0) return {out, nullptr, rows, cols};
  if (input == Input::swiglu) {
    norm::swiglu(x, out, rows, cols, stream);
  } else {
    const std::size_t n = std::size_t(rows) * cols;
    CUDA_CHECK(hipMemcpyAsync(out, x, n * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
    norm::gelu_tanh(out, n, stream);
  }
  return {out, nullptr, rows, cols};
}

void multiply(const Coded& x, const Weight& w, __hip_bfloat16* y, hipStream_t stream) {
  if (x.rows <= 0 || w.rows <= 0) return;
  riverflash::hip::bf16_gemm_nt(hb(static_cast<const __hip_bfloat16*>(x.codes)),
                                hb(static_cast<const __hip_bfloat16*>(w.codes)), hb(w.bias), hb(y), x.rows, w.rows,
                                w.cols, stream);
}

void multiply_add(const Coded& x, const Weight& w, __hip_bfloat16* y, hipStream_t stream) {
  if (x.rows <= 0 || w.rows <= 0) return;
  riverflash::hip::bf16_gemm_nt_add(hb(static_cast<const __hip_bfloat16*>(x.codes)),
                                    hb(static_cast<const __hip_bfloat16*>(w.codes)), hb(w.bias), hb(y), x.rows,
                                    w.rows, w.cols, stream);
}

void quantize_weight(const float* w, const Weight& out, hipStream_t stream) {
  const std::size_t n = std::size_t(out.rows) * out.cols;
  convert_f32_to_bf16(w, static_cast<__hip_bfloat16*>(out.codes), n, stream);
}

void dequantize_weight(const Weight& w, float* out, hipStream_t stream) {
  const std::size_t n = std::size_t(w.rows) * w.cols;
  convert_bf16_to_f32(static_cast<const __hip_bfloat16*>(w.codes), out, n, stream);
}

}  // namespace bf16

}  // namespace tela::linear
