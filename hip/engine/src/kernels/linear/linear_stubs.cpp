// Explicit unsupported-format stubs for gfx1151 P0. INT4/W4A8/NVFP4 are P1/P2
// and must fail loudly, never silently fall back to another path.
#include "kernels/linear/linear.h"

#include <stdexcept>
#include <string>

namespace tela::linear {
namespace {
[[noreturn]] void no(const char* name) {
  throw std::runtime_error(std::string("RiverFlash HIP: ") + name + " is not implemented on gfx1151 (P1/P2)");
}
}  // namespace

namespace int4 {
std::size_t weight_bytes(int, int, int, int) { no("int4::weight_bytes"); }
Weight place_weight(void*, int, int, int, int) { no("int4::place_weight"); }
void prepare_weight(const __half*, const __hip_bfloat16*, const __hip_bfloat16*, const Weight&, hipStream_t) {
  no("int4::prepare_weight");
}
std::size_t coded_bytes(Input, int, int, int, int) { no("int4::coded_bytes"); }
Coded quantize(Input, const __hip_bfloat16*, int, int, const Weight&, void*, hipStream_t) { no("int4::quantize"); }
Coded quantize_norm(const Norm&, __hip_bfloat16*, int, int, int, const Weight&, void*, __hip_bfloat16*, hipStream_t) {
  no("int4::quantize_norm");
}
void multiply(const Coded&, const Weight&, __hip_bfloat16*, hipStream_t) { no("int4::multiply"); }
void multiply_gate(const Coded&, const Weight&, const Gate&, hipStream_t) { no("int4::multiply_gate"); }
void multiply_swiglu(const Coded&, const Weight&, __hip_bfloat16*, hipStream_t) { no("int4::multiply_swiglu"); }
Coded multiply_swiglu_quantize(const Coded&, const Weight&, const Weight&, void*, void*, hipStream_t,
                               const SwiGLUBranch*, int, __hip_bfloat16*) {
  no("int4::multiply_swiglu_quantize");
}
void quantize_residual_weight(const float*, int, int, float, std::uint8_t*, __half*, hipStream_t, int) {
  no("int4::quantize_residual_weight");
}
void add_dequant_residual_weight(float*, int, int, const std::uint8_t*, const __half*, hipStream_t, int) {
  no("int4::add_dequant_residual_weight");
}
}  // namespace int4

namespace w4a8 {
std::size_t coded_bytes(Input, int, int, int, int) { no("w4a8::coded_bytes"); }
Coded quantize(Input, const __hip_bfloat16*, int, int, const Weight&, void*, hipStream_t) { no("w4a8::quantize"); }
Coded quantize_norm(const Norm&, __hip_bfloat16*, int, int, int, const Weight&, void*, __hip_bfloat16*, hipStream_t) {
  no("w4a8::quantize_norm");
}
void multiply(const Coded&, const Weight&, __hip_bfloat16*, hipStream_t) { no("w4a8::multiply"); }
void multiply_gate(const Coded&, const Weight&, const Gate&, hipStream_t) { no("w4a8::multiply_gate"); }
void multiply_swiglu(const Coded&, const Weight&, __hip_bfloat16*, hipStream_t) { no("w4a8::multiply_swiglu"); }
Coded multiply_swiglu_quantize(const Coded&, const Weight&, const Weight&, void*, void*, hipStream_t,
                               const SwiGLUBranch*, int, __hip_bfloat16*) {
  no("w4a8::multiply_swiglu_quantize");
}
}  // namespace w4a8

namespace nvfp4 {
std::size_t weight_bytes(int, int, bool) { no("nvfp4::weight_bytes"); }
Weight place_weight(void*, int, int, int, bool) { no("nvfp4::place_weight"); }
std::size_t coded_bytes(Input, int, int, Path) { no("nvfp4::coded_bytes"); }
Coded quantize(Input, const __hip_bfloat16*, int, int, void*, hipStream_t, int, const __hip_bfloat16*, Path) {
  no("nvfp4::quantize");
}
Coded quantize_norm(const Norm&, __hip_bfloat16*, int, int, int, void*, hipStream_t, int,
                    const __hip_bfloat16*, Path) {
  no("nvfp4::quantize_norm");
}
void multiply(const Coded&, const Weight&, __hip_bfloat16*, hipStream_t, Path) { no("nvfp4::multiply"); }
void multiply_gate(const Coded&, const Weight&, const Gate&, hipStream_t, Path) { no("nvfp4::multiply_gate"); }
void multiply_swiglu(const Coded&, const Weight&, __hip_bfloat16*, hipStream_t, Path, const SwiGLUBranch*, int) {
  no("nvfp4::multiply_swiglu");
}
void quantize_weight(const float*, const Weight&, hipStream_t, bool) { no("nvfp4::quantize_weight"); }
void calibrate_weight(const float*, const __hip_bfloat16*, const Weight&, hipStream_t) { no("nvfp4::calibrate_weight"); }
void dequantize_weight(const Weight&, float*, hipStream_t) { no("nvfp4::dequantize_weight(float)"); }
void dequantize_weight(const Weight&, __hip_bfloat16*, hipStream_t) { no("nvfp4::dequantize_weight(bf16)"); }
void pack_weight_scales(const std::uint8_t*, std::uint8_t*, int, int, hipStream_t) { no("nvfp4::pack_weight_scales"); }
void unpack_weight_scales(const std::uint8_t*, std::uint8_t*, int, int, hipStream_t) { no("nvfp4::unpack_weight_scales"); }
}  // namespace nvfp4

}  // namespace tela::linear
