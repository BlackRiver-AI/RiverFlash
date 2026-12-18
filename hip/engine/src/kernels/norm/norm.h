#include "hip/hip_runtime.h"
#pragma once

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::norm {

struct Range {
  int begin, end, mod;
};

void project_adaln(const float* curve, int n, const __hip_bfloat16* w, const float* bias, int outputs, float* out,
                   hipStream_t stream);

void modulate(const __hip_bfloat16* x, const __hip_bfloat16* weight, float eps, const float* shift,
              const float* scale, int stride, const Range* ranges, int count, int width, __hip_bfloat16* out,
              hipStream_t stream);

void modulate_rows(const __hip_bfloat16* x, const __hip_bfloat16* weight, float eps, const float* shift,
                   const float* scale, int stride, const std::int32_t* row_mod, int rows, int width,
                   __hip_bfloat16* out, hipStream_t stream);

void gate(__hip_bfloat16* x, const __hip_bfloat16* y, const float* gate, int stride, const Range* ranges, int count,
          int width, hipStream_t stream);

void gate_rows(__hip_bfloat16* x, const __hip_bfloat16* y, const float* gate, int stride,
               const std::int32_t* row_mod, int rows, int width, hipStream_t stream);

void rms_norm(const __hip_bfloat16* x, const __hip_bfloat16* weight, int rows, int cols, float eps, __hip_bfloat16* out,
              hipStream_t stream);
void rms_norm(const __half* x, const __half* weight, int rows, int cols, float eps, __half* out, hipStream_t stream);
void rms_norm(const __hip_bfloat16* x, const float* weight, int rows, int cols, float eps, __hip_bfloat16* out,
              hipStream_t stream);
void rms_norm(const __half* x, const float* weight, int rows, int cols, float eps, __half* out, hipStream_t stream);

void layer_norm(const __hip_bfloat16* x, const __hip_bfloat16* weight, const __hip_bfloat16* bias, int rows, int cols,
                float eps, __hip_bfloat16* out, hipStream_t stream);
void layer_norm(const __hip_bfloat16* x, const __half* weight, const __half* bias, int rows, int cols, float eps,
                __hip_bfloat16* out, hipStream_t stream);
void layer_norm(const __hip_bfloat16* x, const float* weight, const float* bias, int rows, int cols, float eps,
                __hip_bfloat16* out, hipStream_t stream);
void layer_norm(const __half* x, const __hip_bfloat16* weight, const __hip_bfloat16* bias, int rows, int cols, float eps,
                __half* out, hipStream_t stream);
void layer_norm(const __half* x, const __half* weight, const __half* bias, int rows, int cols, float eps, __half* out,
                hipStream_t stream);
void layer_norm(const __half* x, const float* weight, const float* bias, int rows, int cols, float eps, __half* out,
                hipStream_t stream);
void layer_norm(const float* x, const __hip_bfloat16* weight, const __hip_bfloat16* bias, int rows, int cols, float eps,
                float* out, hipStream_t stream);
void layer_norm(const float* x, const __half* weight, const __half* bias, int rows, int cols, float eps, float* out,
                hipStream_t stream);
void layer_norm(const float* x, const float* weight, const float* bias, int rows, int cols, float eps, float* out,
                hipStream_t stream);

void add_inplace(__hip_bfloat16* dst, const __hip_bfloat16* src, std::size_t count, hipStream_t stream);

void rms_ada_broadcast(const __hip_bfloat16* x, const __hip_bfloat16* weight, float eps, const float* shift,
                       const float* scale, int rows, int cols, __hip_bfloat16* out, hipStream_t stream);

void layer_ada_broadcast(const __hip_bfloat16* x, const __hip_bfloat16* weight, float eps, const float* shift,
                         const float* scale, int rows, int cols, __hip_bfloat16* out, hipStream_t stream);

void ada_norm_slice(__hip_bfloat16* h, const __hip_bfloat16* res_y, const float* res_gate, const __hip_bfloat16* weight,
                    float eps, const float* shift, const float* scale, int stride, const Range* ranges, int count,
                    int row_begin, int row_count, int cols, bool center_mean, __hip_bfloat16* out, hipStream_t stream,
                    const std::int32_t* row_mod = nullptr);

void gate_broadcast(__hip_bfloat16* h, const __hip_bfloat16* y, const float* scale, int rows, int cols,
                    hipStream_t stream, int stride = 0, const Range* ranges = nullptr, int count = 0,
                    int row_begin = 0, const std::int32_t* row_mod = nullptr);

void swiglu_strip(const __hip_bfloat16* fc1, int row_begin, int row_count, int cols, __hip_bfloat16* out,
                  hipStream_t stream);

void gelu_tanh(__hip_bfloat16* x, std::size_t count, hipStream_t stream);
void gelu_tanh(float* x, std::size_t count, hipStream_t stream);
void gelu_exact(__hip_bfloat16* x, std::size_t count, hipStream_t stream);
void gelu_exact(float* x, std::size_t count, hipStream_t stream);
void silu(__hip_bfloat16* x, std::size_t count, hipStream_t stream);
void silu(float* x, std::size_t count, hipStream_t stream);

void add_f32_to_bf16(__hip_bfloat16* dst, const float* src, std::size_t count, hipStream_t stream);
void f32_to_bf16(const float* src, __hip_bfloat16* dst, std::size_t count, hipStream_t stream);
void bf16_to_f32(const __hip_bfloat16* x, float* out, std::size_t count, hipStream_t stream);
void f16_to_f32(const __half* src, float* dst, std::size_t count, hipStream_t stream);
void f16_to_bf16_inplace(void* data, std::size_t count, hipStream_t stream);
void add_bias(__hip_bfloat16* y, const __hip_bfloat16* bias, int rows, int cols, hipStream_t stream);
void geglu_tanh(const __hip_bfloat16* gate, const __hip_bfloat16* up, __hip_bfloat16* out, std::size_t count,
                hipStream_t stream);
void swiglu(const __hip_bfloat16* gate_up, __hip_bfloat16* out, int rows, int cols, hipStream_t stream);

std::size_t group_norm_stats_workspace_bytes(int frames, int hw, int groups) noexcept;
std::size_t group_norm_workspace_bytes(int frames, int hw, int groups) noexcept;
void group_norm_stats_bf16(const __hip_bfloat16* x, float2* stats_out, void* workspace, int frames, int hw,
                           int channels, int groups, float eps, hipStream_t stream);
void group_norm_apply_bf16(const __hip_bfloat16* x, const float2* stats, const float* weight, const float* bias,
                           __hip_bfloat16* out, int frames, int hw, int channels, int groups, bool silu,
                           hipStream_t stream);
void group_norm_bf16(const __hip_bfloat16* x, const float* weight, const float* bias, __hip_bfloat16* out,
                     void* workspace, int frames, int hw, int channels, int groups, float eps, bool silu,
                     hipStream_t stream);

}
