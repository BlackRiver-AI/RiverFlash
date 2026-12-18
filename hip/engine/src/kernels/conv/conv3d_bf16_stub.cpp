// BF16 3D convolution is only used by the optional LatentUpscaler path, which
// is not part of the first gfx1151 milestone. Fail explicitly if requested.
#include "hip/hip_runtime.h"
#include "kernels/conv/conv3d_bf16.h"

#include <stdexcept>

namespace tela::conv {

bool supports_bf16_3d(int, int) noexcept { return false; }

void conv3d_bf16(const Conv3dParams&, hipStream_t) {
  throw std::runtime_error("RiverFlash HIP: conv3d_bf16 (LatentUpscaler) is not implemented on gfx1151");
}

void im2col_2d(const __hip_bfloat16*, __hip_bfloat16*, int, int, int, int, int, int, int, int, hipStream_t) {
  throw std::runtime_error("RiverFlash HIP: im2col_2d (LatentUpscaler) is not implemented on gfx1151");
}

void im2col_3d(const __hip_bfloat16*, const __hip_bfloat16*, __hip_bfloat16*, int, int, int, int, int, int, int, int,
               int, bool, int, int, int, int, int, hipStream_t) {
  throw std::runtime_error("RiverFlash HIP: im2col_3d (LatentUpscaler) is not implemented on gfx1151");
}

}  // namespace tela::conv
