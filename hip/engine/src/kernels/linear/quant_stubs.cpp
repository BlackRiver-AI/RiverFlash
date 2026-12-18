// RiverFlash HIP: INT4/NVFP4 calibration and cache-key helpers are not
// implemented on gfx1151. Dense INT8 and BF16 inference do not call them, and
// any attempt to use the unsupported quantisation paths fails loudly.
#include "hip/hip_runtime.h"
#include "kernels/linear/calibrate_int4.h"
#include "kernels/linear/hessian_gptq.h"
#include "kernels/linear/nvfp4_internal.h"

#include <stdexcept>
#include <string>

namespace tela::linear {
namespace {
[[noreturn]] void no(const char* what) {
  throw std::runtime_error(std::string("RiverFlash HIP: ") + what + " is not implemented on gfx1151 (P1/P2)");
}
}  // namespace

namespace nvfp4 {
std::size_t weight_bytes(int, int, bool, int) { no("nvfp4::weight_bytes(rank)"); }
Weight place_weight(void*, int, int, int, bool, int) { no("nvfp4::place_weight(rank)"); }
std::size_t coded_bytes(Input, int, int, Path, int) { no("nvfp4::coded_bytes(rank)"); }
Coded quantize(Input, const __hip_bfloat16*, int, int, const Weight&, void*, hipStream_t, Path) {
  no("nvfp4::quantize(weighted)");
}
Coded quantize_norm(const Norm&, __hip_bfloat16*, int, int, int, const Weight&, void*, __hip_bfloat16*, hipStream_t,
                    Path) {
  no("nvfp4::quantize_norm(weighted)");
}
void project_lora_down(const __hip_bfloat16*, const Weight&, int, __hip_bfloat16*, hipStream_t) {
  no("nvfp4::project_lora_down");
}
void fold_smooth_lora_down(const __hip_bfloat16*, const __hip_bfloat16*, __hip_bfloat16*, int, int, hipStream_t) {
  no("nvfp4::fold_smooth_lora_down");
}
void calibrate_weight(const float*, const __hip_bfloat16*, const Weight&, hipStream_t, __hip_bfloat16*) {
  no("nvfp4::calibrate_weight(rank)");
}
}  // namespace nvfp4

namespace int4 {

CalibrateOptions default_calibrate_options() { return {}; }

int calibration_rank_for_block(int, int) { no("int4::calibration_rank_for_block"); }

std::string compute_cache_key(const CacheKeyInputs&, std::string_view, const CalibrateOptions*) {
  no("int4::compute_cache_key");
}

std::filesystem::path default_cache_path(std::string_view, std::string_view) {
  no("int4::default_cache_path");
}

Calibrator::Calibrator(int, int, int, CalibrateOptions) { no("int4::Calibrator"); }

Calibrator::RawDeviceOut Calibrator::calibrate_layer(float*, const __hip_bfloat16*, int, int, int, const Weight&,
                                                     hipStream_t) {
  no("int4::Calibrator::calibrate_layer");
}

}  // namespace int4

namespace hessian_gptq {

Engine::Engine(int, int, int) { no("hessian_gptq::Engine"); }

CholeskyResult Engine::cholesky_lower_f64(const double*, double*, int, double, hipStream_t) {
  no("hessian_gptq::cholesky_lower_f64");
}
CholeskyResult Engine::cholesky_upper_ul_f64(const double*, double*, int, double, hipStream_t) {
  no("hessian_gptq::cholesky_upper_ul_f64");
}
void Engine::trtri_upper_f64(double*, int, hipStream_t) { no("hessian_gptq::trtri_upper_f64"); }
void Engine::invert_spd_f64(const double*, double*, double*, int, double, CholeskyResult&, hipStream_t) {
  no("hessian_gptq::invert_spd_f64");
}
double Engine::residual_cholesky_lower_f64(const double*, const double*, int, hipStream_t) {
  no("hessian_gptq::residual_cholesky_lower_f64");
}
double Engine::residual_inverse_f64(const double*, const double*, int, hipStream_t) {
  no("hessian_gptq::residual_inverse_f64");
}
Int4LayerOut Engine::calibrate_int4_layer(const float*, const __hip_bfloat16*, const double*, int, int,
                                          const Int4Config&, hipStream_t) {
  no("hessian_gptq::calibrate_int4_layer");
}
Nvfp4LayerOut Engine::calibrate_nvfp4_layer(const float*, const __hip_bfloat16*, const double*, int, int,
                                            const Nvfp4Config&, hipStream_t) {
  no("hessian_gptq::calibrate_nvfp4_layer");
}
AlphaSearchResult Engine::search_smooth_alpha(const float*, const __hip_bfloat16*, const __hip_bfloat16*, int, int,
                                              float, int, int, ActQuant, std::span<const float>, float, float,
                                              hipStream_t, bool) {
  no("hessian_gptq::search_smooth_alpha");
}

}  // namespace hessian_gptq

}  // namespace tela::linear
