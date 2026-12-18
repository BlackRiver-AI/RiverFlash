// TAE preview decoding is not part of the first gfx1151 milestone. Loading a
// TAE checkpoint fails explicitly; callers can run with --preview off or the
// linear preview path.
#include "hip/hip_runtime.h"
#include "models/h3/tae.h"

#include <stdexcept>

namespace tela::tae {

struct Decoder::Impl {};

Decoder::Decoder(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
Decoder::~Decoder() = default;

bool Decoder::is_taeh3_file(const std::filesystem::path&) { return false; }

std::unique_ptr<Decoder> Decoder::load(const std::filesystem::path&, int) {
  throw std::runtime_error("RiverFlash HIP: TAE preview decoder is not implemented on gfx1151; use --preview off");
}

void Decoder::release_gpu() noexcept {}

VideoResult Decoder::decode_video(const float*, bool, int, int, int, float, hipStream_t, DecodeOptions) {
  throw std::runtime_error("RiverFlash HIP: TAE preview decoder is not implemented on gfx1151");
}

}  // namespace tela::tae
