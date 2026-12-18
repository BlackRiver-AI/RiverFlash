// RiverFlash HIP model family registry: MiniMax-H3 and native RelayVSR are wired
// into this engine. Encoder quantisation export and other auxiliary families
// (SeedVR2, Ideogram 4.6) are intentionally not registered.
#include "hip/hip_runtime.h"
#include "engine/engine_internal.h"
#include "models/h3/codecopsd.h"
#include "models/h3/pipeline.h"
#include "models/h3/refmod.h"
#include "models/relayvsr/pipeline.h"

#include <stdexcept>
#include <string>

namespace tela::engine {

bool codec_gazer_available() { return has_codec_gazer(); }

std::optional<float> parse_refmod_retention(std::string_view text) { return refmod::parse_retention_preset(text); }

RefModSummary build_refmod(const RefModBuild& req) { return refmod::build_bundle(req); }

namespace detail {

std::span<const Family> builtin_families() {
  static const Family k_families[] = {models::h3::family(), models::relayvsr::family()};
  return k_families;
}

bool try_quantize_encoder(const Options&, const std::filesystem::path&, hipStream_t, tela_progress_fn, void*) {
  throw std::runtime_error("RiverFlash HIP: text-encoder quantisation export is not implemented on gfx1151");
}

}  // namespace detail

}  // namespace tela::engine
