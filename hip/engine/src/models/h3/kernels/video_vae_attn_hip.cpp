// RiverFlash HIP video-VAE attention. The INT8 video decoder uses the BF16
// attention path (launch_dec_attend_bf16); each tile is independent full
// non-causal attention with unweighted QK RMSNorm and 24-pair 3D RoPE.
// The INT4 quantising attention path is unsupported on gfx1151 and fails loudly.
#include "hip/hip_runtime.h"
#include "models/h3/kernels/video_vae_kernels.h"

#include "core/check.h"
#include "kernels/flash/flash.h"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <stdexcept>

namespace tela::vae {

std::size_t dec_attn_workspace_bytes(int B, int S) {
  (void)B;
  (void)S;
  // flash::attend manages its own online-softmax state; no scratch is needed.
  return 128;
}

void launch_dec_attend_bf16(const __hip_bfloat16* qkv, const float2* rope, int B, int S, void* workspace,
                            __hip_bfloat16* out, hipStream_t stream) {
  (void)workspace;
  if (B <= 0 || S <= 0) return;
  if (!qkv || !rope || !out) throw std::invalid_argument("vae::launch_dec_attend_bf16: null pointer");
  for (int b = 0; b < B; ++b) {
    __hip_bfloat16* base = const_cast<__hip_bfloat16*>(qkv + std::size_t(b) * S * k_dec_qkv_dim);
    flash::Args a{};
    a.q = base;
    a.k = base + k_dec_head_dim;
    a.v = base + 2 * k_dec_head_dim;
    a.row_stride = k_dec_qkv_dim;
    a.head_stride = 3 * k_dec_head_dim;
    a.rows = S;
    a.q_heads = k_dec_heads;
    a.kv_heads = k_dec_heads;
    a.head_dim = k_dec_head_dim;
    a.norm = flash::Norm::rms;
    a.eps = k_dec_eps;
    a.rope = rope;
    a.rope_pairs = k_dec_rope_pairs;
    a.mask = flash::Mask::full;
    a.out = out + std::size_t(b) * S * (k_dec_heads * k_dec_head_dim);
    flash::attend(a, stream);
  }
}

void launch_dec_attend_quant(const __hip_bfloat16*, const float2*, int, int, void*, std::uint8_t*, __half*, int,
                             hipStream_t) {
  throw std::runtime_error(
      "RiverFlash HIP: video VAE INT4 attention (launch_dec_attend_quant) is not implemented on gfx1151; "
      "use --quant vae-video-dec=int8");
}

}  // namespace tela::vae
