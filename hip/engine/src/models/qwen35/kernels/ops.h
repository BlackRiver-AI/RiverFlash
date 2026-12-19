#include "hip/hip_runtime.h"
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::qwen35::ops {

void rms_norm_f32(const float* x, const float* weight, int rows, int cols, float eps, float* out, hipStream_t stream);
void add_f32(float* x, const float* y, std::size_t n, hipStream_t stream);
void swiglu_f32(const float* gate_up, float* out, int rows, int half_cols, hipStream_t stream);
void gated_rmsnorm_silu_f32(const float* x, const float* gate, const float* weight, int rows, int cols, float eps,
                            float* out, hipStream_t stream);
void conv1d_silu_f32(const float* x, const float* weight, int tokens, int channels, int k, float* out,
                     hipStream_t stream);
void gdn_prepare_f32(const float* conv, int conv_stride, const float* a, const float* b, const float* a_log,
                     const float* dt_bias, int tokens, int key_dim, int v_heads, float* q_norm, float* k_norm,
                     float* g, float* beta, hipStream_t stream);
std::size_t gdn_prefill_scratch_floats(int tokens, int heads);
void gdn_prefill_f32(const float* q, const float* k, const float* conv, int conv_stride, const float* g,
                     const float* beta, int tokens, int key_dim, int heads, float* out, float* scratch,
                     hipStream_t stream);
void linear_f32(const float* x, const float* weight, int rows, int cols, int inner, float* out, hipStream_t stream);
std::size_t causal_prefill_scratch_floats(int rows, int heads, int dim);
void causal_prefill_f32(const float* q, const float* k, const float* v, int rows, int heads, int kv_heads, int dim,
                        float* out, float* scratch, hipStream_t stream);
void mrope_table_f32(const float* positions, int rows, float2* table, hipStream_t stream);
void qk_norm_rope_f32(float* q, int q_heads, float* k, int kv_heads, int tokens, int head_dim, int rotary_dim,
                      const float* q_weight, const float* k_weight, const float2* rope, float eps,
                      hipStream_t stream);
void split_q_gate_f32(const float* qg, float* q, float* gate, int tokens, int heads, int head_dim, hipStream_t stream);
void mul_sigmoid_f32(float* x, const float* gate, std::size_t n, hipStream_t stream);
void add_scaled_stride_f32(float* dst, const float* src, int rows, int cols, int dst_stride, int dst_col_offset,
                           float scale, hipStream_t stream);
void scatter_f32(float* dst, const float* src, const std::int32_t* rows, int count, int cols, hipStream_t stream);
void convrot_quantize_f32(const float* x, int rows, int cols, std::int8_t* codes, float* scales, hipStream_t stream);
void layer_norm_f32(const float* x, const float* weight, const float* bias, int rows, int cols, float eps, float* out,
                    hipStream_t stream);
void gelu_tanh_f32(float* x, std::size_t n, hipStream_t stream);
void gelu_exact_f32(float* x, std::size_t n, hipStream_t stream);
void swiglu_pair_f32(const float* gate, const float* up, float* out, int rows, int cols, hipStream_t stream);

}  // namespace tela::qwen35::ops
