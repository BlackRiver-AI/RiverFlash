// RiverFlash HIP dense GEMM backend. Row-major DenseGemm maps onto hipBLAS
// column-major GEMM; optional bias is applied by a small HIP epilogue.
#include "kernels/linear/blas.h"

#include "core/check.h"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <mutex>
#include <stdexcept>
#include <string>

namespace tela::linear {
namespace {

hipblasHandle_t handle() {
  static thread_local hipblasHandle_t h = nullptr;
  if (!h) {
    const hipblasStatus_t st = hipblasCreate(&h);
    if (st != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error("hipblasCreate failed with status " + std::to_string(int(st)));
    (void)hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST);
  }
  return h;
}

int dev_attr(hipDeviceAttribute_t attr, int dev) {
  int device = 0;
  if (dev < 0) CUDA_CHECK(hipGetDevice(&device));
  else device = dev;
  int value = 0;
  CUDA_CHECK(hipDeviceGetAttribute(&value, attr, device));
  return value;
}

template <class T>
__global__ void bias_add_kernel(T* __restrict__ y, const T* __restrict__ bias, int m, int n,
                                long long ldy) {
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long total = static_cast<long long>(m) * n;
  if (idx >= total) return;
  const int row = static_cast<int>(idx / n);
  const int col = static_cast<int>(idx % n);
  T* p = y + static_cast<long long>(row) * ldy + col;
  *p = T(static_cast<float>(*p) + static_cast<float>(bias[col]));
}

void apply_bias(const DenseGemm& g, hipStream_t stream) {
  if (!g.bias || g.m <= 0 || g.n <= 0) return;
  const long long ldy = g.ldy > 0 ? g.ldy : g.n;
  const int threads = 256;
  for (int b = 0; b < g.batches; ++b) {
    const long long off = static_cast<long long>(b) * g.stride_y;
    const long long total = static_cast<long long>(g.m) * g.n;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    void* y = static_cast<std::uint8_t*>(g.y) + off * (g.cd_type == HIP_R_32F ? 4 : 2);
    if (g.cd_type == HIP_R_16BF) {
      bias_add_kernel<__hip_bfloat16><<<blocks, threads, 0, stream>>>(
          static_cast<__hip_bfloat16*>(y), static_cast<const __hip_bfloat16*>(g.bias), g.m, g.n, ldy);
    } else if (g.cd_type == HIP_R_16F) {
      bias_add_kernel<__half><<<blocks, threads, 0, stream>>>(
          static_cast<__half*>(y), static_cast<const __half*>(g.bias), g.m, g.n, ldy);
    } else if (g.cd_type == HIP_R_32F) {
      bias_add_kernel<float><<<blocks, threads, 0, stream>>>(
          static_cast<float*>(y), static_cast<const float*>(g.bias), g.m, g.n, ldy);
    } else {
      throw std::runtime_error("dense_gemm: unsupported bias/output type");
    }
  }
  CUDA_CHECK(hipGetLastError());
}

void check_blas(hipblasStatus_t st, const char* what) {
  if (st != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(what) + " failed with hipBLAS status " + std::to_string(int(st)));
}

}  // namespace

std::size_t device_l2_bytes(int dev) {
  const int value = dev_attr(hipDeviceAttributeL2CacheSize, dev);
  return value > 0 ? static_cast<std::size_t>(value) : std::size_t(0);
}

int device_sm(int dev) {
  (void)dev;
  // AMD gfx1151 is not a CUDA SM; report a value that routes to the main path.
  return 110;
}

int device_smem_optin_bytes(int dev) {
  return dev_attr(hipDeviceAttributeMaxSharedMemoryPerBlock, dev);
}

bool try_dense_gemm(const DenseGemm& g, hipStream_t stream) {
  if (g.m == 0 || g.n == 0 || g.k == 0) return true;
  dense_gemm(g, stream);
  return true;
}

void dense_gemm(const DenseGemm& g, hipStream_t stream) {
  if (g.m <= 0 || g.n <= 0 || g.k <= 0) return;
  if (g.batches <= 0 || g.batches > 1) {
    // Batched/strided path below.
  }
  if (g.ab_type != HIP_R_32F && g.ab_type != HIP_R_16F && g.ab_type != HIP_R_16BF)
    throw std::runtime_error("dense_gemm: unsupported input type");
  if (g.cd_type != HIP_R_32F && g.cd_type != HIP_R_16F && g.cd_type != HIP_R_16BF)
    throw std::runtime_error("dense_gemm: unsupported output type");

  const int w_rows = g.trans_w ? g.k : g.n;
  const int x_rows = g.trans_x ? g.m : g.k;
  const int ldw = static_cast<int>(g.ldw > 0 ? g.ldw : w_rows);
  const int ldx = static_cast<int>(g.ldx > 0 ? g.ldx : x_rows);
  const int ldy = static_cast<int>(g.ldy > 0 ? g.ldy : g.n);
  const hipblasOperation_t ta = g.trans_w ? HIPBLAS_OP_T : HIPBLAS_OP_N;
  const hipblasOperation_t tb = g.trans_x ? HIPBLAS_OP_T : HIPBLAS_OP_N;
  const int m_arg = g.n, n_arg = g.m, k_arg = g.k;

  float alpha_f = g.alpha, beta_f = g.beta;
  __half alpha_h = __float2half(g.alpha), beta_h = __float2half(g.beta);
  const void* alpha = &alpha_f;
  const void* beta = &beta_f;
  if (g.compute == HIPBLAS_COMPUTE_16F) { alpha = &alpha_h; beta = &beta_h; }

  // AMD gfx1151 has no TF32 tensor path; run TF32-requested GEMMs in full FP32.
  hipblasComputeType_t compute = g.compute;
  if (compute == HIPBLAS_COMPUTE_32F_FAST_TF32) compute = HIPBLAS_COMPUTE_32F;

  hipblasHandle_t h = handle();
  check_blas(hipblasSetStream(h, stream), "hipblasSetStream");
  if (g.batches > 1) {
    const long long sw = g.stride_w, sx = g.stride_x, sy = g.stride_y > 0 ? g.stride_y : static_cast<long long>(g.m) * g.n;
    check_blas(hipblasGemmStridedBatchedEx(
                   h, ta, tb, m_arg, n_arg, k_arg, alpha, g.w, g.ab_type, ldw, sw, g.x, g.ab_type, ldx, sx,
                   beta, g.y, g.cd_type, ldy, sy, g.batches, compute, HIPBLAS_GEMM_DEFAULT),
               "hipblasGemmStridedBatchedEx");
  } else {
    check_blas(hipblasGemmEx(h, ta, tb, m_arg, n_arg, k_arg, alpha, g.w, g.ab_type, ldw, g.x, g.ab_type, ldx,
                             beta, g.y, g.cd_type, ldy, compute, HIPBLAS_GEMM_DEFAULT),
               "hipblasGemmEx");
  }
  apply_bias(g, stream);
}

void sm75_bf16_dense_gemm(const DenseGemm& g, hipStream_t stream) {
  dense_gemm(g, stream);
}

void sgemm_rm(bool trans_a, bool trans_b, int m, int n, int k, float alpha, const float* a, int lda,
              const float* b, int ldb, float beta, float* c, int ldc, bool use_tf32, void* ws,
              std::size_t ws_bytes, hipStream_t stream) {
  (void)use_tf32; (void)ws; (void)ws_bytes;
  const hipblasOperation_t op_a = trans_a ? HIPBLAS_OP_T : HIPBLAS_OP_N;
  const hipblasOperation_t op_b = trans_b ? HIPBLAS_OP_T : HIPBLAS_OP_N;
  hipblasHandle_t h = handle();
  check_blas(hipblasSetStream(h, stream), "hipblasSetStream");
  check_blas(hipblasSgemm(h, op_b, op_a, n, m, k, &alpha, b, ldb, a, lda, &beta, c, ldc), "hipblasSgemm");
}

}  // namespace tela::linear
