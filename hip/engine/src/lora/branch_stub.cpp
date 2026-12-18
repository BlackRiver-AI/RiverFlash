// Runtime LoRA branch support is not ported to gfx1151 in this milestone.
// Stock inference (no branch adapters) works; requesting a runtime branch
// LoRA fails explicitly instead of being silently ignored.
#include "hip/hip_runtime.h"
#include "lora/lora.h"
#include "lora/lora_internal.cuh"

#include "kernels/linear/blas.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace tela::lora {
namespace {

bool has_active(std::span<const Factors> factors) noexcept {
  for (const Factors& f : factors) {
    if (f.scale == 0.f) continue;
    if (f.kind == AdapterKind::lora && f.lora.rank <= 0) continue;
    return true;
  }
  return false;
}

[[noreturn]] void no_branch() {
  throw std::runtime_error(
      "RiverFlash HIP: runtime LoRA branch adapters (:branch) are not implemented on gfx1151; "
      "use --lora none or a folded adapter");
}

}  // namespace

namespace detail {

void bf16_gemm(const __hip_bfloat16* x, const __hip_bfloat16* w, __hip_bfloat16* y, int m, int n, int k,
               std::int64_t ldx, std::int64_t ldy, float alpha, float beta, void* ws, std::size_t ws_bytes,
               hipStream_t stream, bool trans_w) {
  if (m == 0 || n == 0 || k == 0) return;
  const linear::DenseGemm g{
      .w = w, .x = x, .y = y, .m = m, .n = n, .k = k,
      .ab_type = HIP_R_16BF, .cd_type = HIP_R_16BF, .compute = HIPBLAS_COMPUTE_32F,
      .ldx = ldx, .ldy = ldy, .alpha = alpha, .beta = beta,
      .workspace = ws, .workspace_bytes = ws_bytes,
      .ldw = trans_w ? k : n, .trans_w = trans_w, .trans_x = false,
  };
  linear::dense_gemm(g, stream);
}

}  // namespace detail

std::size_t branch_scratch_bytes(std::span<const Factors> factors, int, int, linear::Input, bool, int) {
  if (has_active(factors)) no_branch();
  return 0;
}

std::size_t down_scratch_bytes(std::span<const Factors> factors, int) {
  if (has_active(factors)) no_branch();
  return 0;
}

int branch_down(std::span<const Factors> factors, const __hip_bfloat16*, int, int, void*, linear::SwiGLUBranch*, int,
                hipStream_t) {
  if (has_active(factors)) no_branch();
  return 0;
}

void branch(std::span<const Factors> factors, linear::Input, const __hip_bfloat16*, int, int, __hip_bfloat16*, void*,
            hipStream_t, int) {
  if (has_active(factors)) no_branch();
}

bool can_share_down(std::span<const Factors>, int, int) noexcept { return false; }

void branch_slices(const Factors& factor, const __hip_bfloat16*, int, int, int, std::span<const BranchSlice>, void*,
                   hipStream_t) {
  if (factor.scale != 0.f) no_branch();
}

bool try_branch_swiglu(std::span<const Factors> factors, const __hip_bfloat16*, int, int, __hip_bfloat16*,
                       __hip_bfloat16*, void*, hipStream_t, int) {
  if (has_active(factors)) no_branch();
  return false;
}

void branch_gate(std::span<const Factors> factors, linear::Input, const __hip_bfloat16*, int, int, const linear::Gate&,
                 void*, hipStream_t, int) {
  if (has_active(factors)) no_branch();
}

}  // namespace tela::lora
