#pragma once
// RiverFlash HIP backend surface. This is the AMD path; it does not include or
// depend on CUDA. The upstream CUDA sources remain under native/ as reference.
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_bf16.h>

#include <cstdint>

namespace riverflash::hip {

// C[M,N] = A[M,K] * B[K,N], A row-major bf16, B row-major bf16, C f32.
// M and N should be multiples of 32, K a multiple of 16 for the fast path.
void bf16_gemm(const hip_bfloat16* a, const hip_bfloat16* b, float* c,
               int m, int n, int k, hipStream_t stream = nullptr);

// C[M,N] = A[M,K] * B[N,K]^T + bias[N], A row-major bf16, B row-major bf16
// (weights stored [out, in]), C row-major bf16, bias optional.
void bf16_gemm_nt(const hip_bfloat16* a, const hip_bfloat16* b, const hip_bfloat16* bias,
                  hip_bfloat16* c, int m, int n, int k, hipStream_t stream = nullptr);
// Same as bf16_gemm_nt, but adds into c (residual accumulation).
void bf16_gemm_nt_add(const hip_bfloat16* a, const hip_bfloat16* b, const hip_bfloat16* bias,
                      hip_bfloat16* c, int m, int n, int k, hipStream_t stream = nullptr);

// Groupwise INT8 GEMM with symmetric per-row/per-column group scales.
// A: int8 [M,K] row-major,  a_scale: f32 [M, K/group]
// B: int8 [N,K] row-major (transposed weights), b_scale: f32 [N, K/group]
// C: f32 [M,N]
void i8_groupwise_gemm(const std::int8_t* a, const float* a_scale,
                       const std::int8_t* b, const float* b_scale,
                       float* c, int m, int n, int k, int group,
                       hipStream_t stream = nullptr);

// Per-row scaled INT8 GEMM: A[M,K] int8 + a_scale[M], B[N,K] int8 + b_scale[N],
// C[M,N] bf16. B is the transposed weight matrix (same layout as H3 checkpoints).
void i8_rowwise_gemm(const std::int8_t* a, const float* a_scale,
                     const std::int8_t* b, const float* b_scale,
                     hip_bfloat16* c, int m, int n, int k,
                     hipStream_t stream = nullptr, const hip_bfloat16* bias = nullptr);

// ConvRot INT8 activation quantization: 256-element 2D Walsh-Hadamard per group,
// one absmax scale per row. Requires cols % 256 == 0.
void convrot_quantize_bf16(const hip_bfloat16* x, std::int8_t* codes, float* scale,
                           int rows, int cols, hipStream_t stream = nullptr);
void convrot_quantize_bf16_stochastic(const hip_bfloat16* x, std::int8_t* codes, float* scale,
                                      int rows, int cols, std::uint64_t seed, hipStream_t stream = nullptr);
// Inverse of the same orthogonal 256-point 2D Walsh-Hadamard: int8 codes * per-row scale -> float.
void convrot_dequantize_f32(const std::int8_t* codes, const float* scale, float* out,
                            int rows, int cols, hipStream_t stream = nullptr);

// RMSNorm: y[r,i] = x[r,i] * w[i] / sqrt(mean(x[r,:]^2) + eps).
void rmsnorm_bf16(const hip_bfloat16* x, const hip_bfloat16* w, hip_bfloat16* y,
                  int rows, int cols, float eps, hipStream_t stream = nullptr);

// In-place rotary embedding on [rows, heads, dim] bf16 with cos/sin [rows, dim/2] f32.
void rope_bf16(hip_bfloat16* x, const float* cos, const float* sin,
               int rows, int heads, int dim, hipStream_t stream = nullptr);

// Causal GQA scaled dot-product attention. Q [T,H,D], K/V [T,Hkv,D], O [T,H,D] bf16.
void attention_bf16(const hip_bfloat16* q, const hip_bfloat16* k, const hip_bfloat16* v,
                    hip_bfloat16* o, int t, int heads, int kv_heads, int dim,
                    hipStream_t stream = nullptr);

}  // namespace riverflash::hip
