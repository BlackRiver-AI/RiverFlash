#include "hip/hip_runtime.h"
#pragma once

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::models::seedvr2::vae_ops {

void rgb_u8_to_bf16_pad(const std::uint8_t* rgb_u8, __hip_bfloat16* out_bf16, int t_in, int h_in, int w_in, int t_pad,
                        int h_pad, int w_pad, hipStream_t stream);

void rgb_u8_to_f32_norm(const std::uint8_t* rgb_u8, float* out_f32, std::size_t count, hipStream_t stream);

void bf16_to_f32_crop(const __hip_bfloat16* in_bf16, float* out_f32, int t_out, int h_pad, int w_pad, int h_out,
                      int w_out, hipStream_t stream);

void f32_to_rgb_u8(const float* in_f32, std::uint8_t* out_u8, int t, int h_in, int w_in, int h_out, int w_out,
                   hipStream_t stream);

void split_latent_mean_scale(const __hip_bfloat16* enc_out_ndhwc, float* lat_cthw, int t_lat, int h_lat, int w_lat,
                             float scale, hipStream_t stream);

void unscale_latent_to_ndhwc(const float* lat_cthw, __hip_bfloat16* dst_ndhwc, int t_lat, int h_lat, int w_lat,
                             float inv_scale, hipStream_t stream);

void pixel_shuffle_3d(const __hip_bfloat16* src, __hip_bfloat16* dst, int frames, int h, int w, int channels,
                      int temporal_ratio, bool drop_head, hipStream_t stream);

void collapse_temporal_weights_t1(const __hip_bfloat16* w_3d, __hip_bfloat16* w_2d, std::size_t elems_per_dt,
                                  hipStream_t stream);

}
