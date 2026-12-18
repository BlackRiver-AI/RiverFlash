#include "hip/hip_runtime.h"
#pragma once

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::models::relayvsr::ops {

void u8_to_lq(const std::uint8_t* rgb_u8, __hip_bfloat16* out_rows, int frames, int h_in, int w_in, int h_lat,
              int w_lat, int upscale_factor, hipStream_t stream);

void rms_norm_silu(const __hip_bfloat16* x, const __hip_bfloat16* weight, __hip_bfloat16* out, int rows, int cols,
                   float eps, hipStream_t stream);

void patch_gather_2x2_f32(const float* x_cthw, float* out_f32, int total_frames, int start_frame, int frames, int h_lat,
                          int w_lat, int channels, hipStream_t stream);

void add_f32_bias_to_bf16_sum(__hip_bfloat16* dst_bf16, const float* patch_f32, const float* bias_f32, int rows,
                              int cols, hipStream_t stream);

void stage_wan_block_mod(const __hip_bfloat16* e0_6d, const __hip_bfloat16* blk_mod_6d, float* out_6d, int dim,
                         hipStream_t stream);

void stage_wan_head_mod(const __hip_bfloat16* e_1d, const __hip_bfloat16* head_mod_2d, float* out_shift, float* out_scale,
                        int dim, hipStream_t stream);

void full_rmsnorm_rope_hd128(__hip_bfloat16* x, const __hip_bfloat16* weight, const float2* rope, int rows, int dim,
                             float eps, hipStream_t stream);

void kv_cache_quantize(const __hip_bfloat16* src_k, const __hip_bfloat16* src_v, std::int8_t* cache_k,
                       __hip_bfloat16* scale_k, std::int8_t* cache_v, __hip_bfloat16* scale_v, int src_frames,
                       int store_new, int dst_offset, int hw, int heads, int head_dim, hipStream_t stream);

void kv_cache_dequantize(const std::int8_t* cache_k, const __hip_bfloat16* scale_k, const std::int8_t* cache_v,
                         const __hip_bfloat16* scale_v, __hip_bfloat16* dst_k, __hip_bfloat16* dst_v, int past_frames,
                         int hw, int heads, int head_dim, hipStream_t stream);

void unpatchify_and_flow_step(const __hip_bfloat16* head_out, const float* x1_cthw, __hip_bfloat16* z0_fhwc,
                              float* v_out_cthw, int total_frames, int start_frame, int frames, int h_lat, int w_lat,
                              int channels, hipStream_t stream);

void u8_to_lr_padded(const std::uint8_t* rgb_u8, __hip_bfloat16* out_bf16, int frames, int h_in, int w_in, int h_lq,
                     int w_lq, hipStream_t stream);

void conv2d_3ch_s2_silu(const __hip_bfloat16* x_hwc3, const __hip_bfloat16* w_ohwi, const float* bias_f32,
                        __hip_bfloat16* out_hwc, int h_in, int w_in, int c_out, hipStream_t stream);

void rms_norm_add_embed(const __hip_bfloat16* x, const __hip_bfloat16* weight, const __hip_bfloat16* embed,
                        __hip_bfloat16* out, int rows, int cols, float eps, hipStream_t stream);

void apply_rope_hd64(const __hip_bfloat16* src, const float2* rope, __hip_bfloat16* dst, int rows, int heads,
                     hipStream_t stream);

void qkv_rope_norm_hd64(const __hip_bfloat16* qkv_in, const __hip_bfloat16* key_norm, const __hip_bfloat16* val_norm,
                        const float2* rope, __hip_bfloat16* q_out, __hip_bfloat16* k_raw_out, __hip_bfloat16* k_rot_out,
                        __hip_bfloat16* v_out, int rows, int q_heads, int kv_heads, float eps, hipStream_t stream);

void fused_residual_bicubic_u8(const __hip_bfloat16* res_tokens, const __hip_bfloat16* lr_padded,
                               std::uint8_t* out_rgb_u8, int h_lat, int w_lat, int out_h, int out_w, float detail,
                               int upscale_factor, hipStream_t stream);

void fused_residual_bicubic_f32(const __hip_bfloat16* res_tokens, const __hip_bfloat16* lr_padded, float* out_chw_f32,
                                int h_lat, int w_lat, int out_h, int out_w, float detail, int upscale_factor,
                                hipStream_t stream);

void fill_normal_f32(float* out, std::size_t count, std::uint64_t seed, hipStream_t stream);

}
