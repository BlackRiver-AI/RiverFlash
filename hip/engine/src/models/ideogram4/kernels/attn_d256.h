#include "hip/hip_runtime.h"
#pragma once

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>

namespace tela::models::ideogram4::kernels {

inline constexpr float k_attn_d256_scale_log2 = 0.0625f * 1.4426950408889634074f;

void qk_norm_rope_d256_to_f16(const __hip_bfloat16* qkv_bf16, __half* qkv_f16, const __hip_bfloat16* norm_q_w,
                              const __hip_bfloat16* norm_k_w, const float* cos_tbl, const float* sin_tbl, int tokens,
                              int heads, float eps, hipStream_t stream);

void attn_d256(const __half* qkv_f16, __hip_bfloat16* out, int tokens, int heads, hipStream_t stream);

bool fp8_attn_supported() noexcept;

std::size_t fp8_attn_workspace_bytes(int tokens, int heads) noexcept;

void attn_d256_fp8(const __half* qkv_f16, __hip_bfloat16* out, void* workspace, std::size_t workspace_bytes,
                   int tokens, int heads, hipStream_t stream);

}
