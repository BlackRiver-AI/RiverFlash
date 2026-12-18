// HIP implementation of the small l2 probe API used by diagnostics.
#include "hip/hip_runtime.h"
#include "kernels/common/l2.h"

#include <string>

namespace tela::l2 {

bool hints_enabled() { return false; }

int cuda_toolkit_version() { return 7000; }

std::string_view compiled_cuda_architectures() noexcept { return "gfx1151"; }

KernelProbe probe_kernel_image(int device) noexcept {
  int count = 0;
  if (device < 0) return KernelProbe{.ok = false, .error_code = int(hipErrorInvalidDevice), .error_name = "hipErrorInvalidDevice"};
  if (hipGetDeviceCount(&count) != hipSuccess || count <= 0)
    return KernelProbe{.ok = false, .error_code = int(hipErrorNoDevice), .error_name = "hipErrorNoDevice"};
  if (device >= count)
    return KernelProbe{.ok = false, .error_code = int(hipErrorInvalidDevice), .error_name = "hipErrorInvalidDevice"};
  return KernelProbe{.ok = true};
}

}  // namespace tela::l2
