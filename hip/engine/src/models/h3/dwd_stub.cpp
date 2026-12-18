// SolH3DWDHead (fast 4-step DWD decoder) is not ported to gfx1151 yet. Any
// attempt to load or run a DWD adapter fails explicitly.
#include "hip/hip_runtime.h"
#include "models/h3/dwd_head.h"
#include "models/h3/kernels/dwd_kernels.h"

#include <algorithm>
#include <stdexcept>

namespace tela::model {

struct SolH3DWDHead::Impl {};

SolH3DWDHead::SolH3DWDHead(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
SolH3DWDHead::~SolH3DWDHead() = default;

int SolH3DWDHead::output_frames(int video_t) {
  if (video_t <= 0) return 0;
  int frames = 0;
  for (int rem = video_t; rem > 0; rem -= dwd::k_block_t) {
    const int n = std::min(dwd::k_block_t, rem);
    frames += dwd::k_first_t + (n - 1) * dwd::k_patch_t;
  }
  return frames;
}

int SolH3DWDHead::validate(const std::filesystem::path&) {
  throw std::runtime_error("RiverFlash HIP: SolH3DWDHead adapter is not implemented on gfx1151");
}

std::size_t SolH3DWDHead::working_set_bytes(const std::filesystem::path&, int, int, int) {
  throw std::runtime_error("RiverFlash HIP: SolH3DWDHead adapter is not implemented on gfx1151");
}

std::unique_ptr<SolH3DWDHead> SolH3DWDHead::load(const std::filesystem::path&, hipStream_t) {
  throw std::runtime_error("RiverFlash HIP: SolH3DWDHead adapter is not implemented on gfx1151");
}

DwdOutput SolH3DWDHead::decode(const __hip_bfloat16*, const float*, int, int, int, Arena&, hipStream_t) const {
  throw std::runtime_error("RiverFlash HIP: SolH3DWDHead adapter is not implemented on gfx1151");
}

}  // namespace tela::model
