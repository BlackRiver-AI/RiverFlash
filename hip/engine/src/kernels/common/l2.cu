#include "hip/hip_runtime.h"
#include "kernels/common/l2.h"
#include "core/check.h"
#include "kernels/common/l2.cuh"
#include "tela_cuda_archs.h"

#ifndef TELA_CUDA_ARCHITECTURES_STR
#define TELA_CUDA_ARCHITECTURES_STR ""
#endif

namespace tela::l2 {
namespace {

__global__ void kernel_image_probe() {}

}

bool hints_enabled() {
  return TELA_L2_HINTS != 0;
}

int cuda_toolkit_version() {
#if defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__)
  return __CUDACC_VER_MAJOR__ * 1000 + __CUDACC_VER_MINOR__ * 10;
#else
  return CUDART_VERSION;
#endif
}

std::string_view compiled_cuda_architectures() noexcept {
  return TELA_CUDA_ARCHITECTURES_STR;
}

KernelProbe probe_kernel_image(int device) noexcept {
  auto fail = [](hipError_t err, bool missing = false) noexcept {
    (void)hipGetLastError();
    const char* name = hipGetErrorName(err);
    return KernelProbe{.ok = false, .error_code = int(err), .error_name = name ? name : "cuda_error", .missing_image = missing};
  };

  if (device < 0) return fail(hipErrorInvalidDevice);
  int count = 0;
  hipError_t err = hipGetDeviceCount(&count);
  if (err == hipSuccess && count <= 0) err = hipErrorNoDevice;
  if (err == hipSuccess && device >= count) err = hipErrorInvalidDevice;
  if (err != hipSuccess) {
    (void)hipGetLastError();
    return fail(err);
  }

  int prev = -1;
  const bool have_prev = hipGetDevice(&prev) == hipSuccess;
  if (!have_prev) (void)hipGetLastError();
  const ScopeGuard restore([&] {
    if (have_prev && hipSetDevice(prev) != hipSuccess) (void)hipGetLastError();
  });

  if (const hipError_t set_err = hipSetDevice(device); set_err != hipSuccess) {
    (void)hipGetLastError();
    return fail(set_err);
  }

  hipFuncAttributes attr{};
  err = hipFuncGetAttributes(&attr,reinterpret_cast<const void*>(kernel_image_probe));
  if (err == hipSuccess) return {.ok = true};
  const bool missing = err == hipErrorNoBinaryForGpu || err == hipErrorInvalidKernelFile ||
                       err == cudaErrorUnsupportedPtxVersion;
  return fail(err, missing);
}

}
