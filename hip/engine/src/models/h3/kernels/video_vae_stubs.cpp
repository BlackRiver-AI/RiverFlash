// Explicit unsupported stubs for the INT4 video-VAE decoder path on gfx1151.
#include "hip/hip_runtime.h"
#include "models/h3/kernels/video_vae_kernels.h"

#include <stdexcept>

namespace tela::vae {

void launch_dec_w4a4_swiglu_quant(const std::uint8_t*, const __half*, int, const std::uint8_t*, const __half*,
                                  const __hip_bfloat16*, int, int, int, std::uint8_t*, __half*, int, hipStream_t) {
  throw std::runtime_error(
      "RiverFlash HIP: video VAE INT4 SwiGLU (launch_dec_w4a4_swiglu_quant) is not implemented on gfx1151; "
      "use --quant vae-video-dec=int8");
}

void launch_dec_w4a4_res(const std::uint8_t*, const __half*, int, const std::uint8_t*, const __half*,
                         const __hip_bfloat16*, const float*, int, int, int, int, __half*, hipStream_t) {
  throw std::runtime_error(
      "RiverFlash HIP: video VAE INT4 residual GEMM (launch_dec_w4a4_res) is not implemented on gfx1151; "
      "use --quant vae-video-dec=int8");
}

}  // namespace tela::vae
