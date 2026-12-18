#pragma once

#include <hipblaslt.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::linear {

std::size_t device_l2_bytes(int dev = -1);
int device_sm(int dev = -1);
int device_smem_optin_bytes(int dev = -1);

struct DenseGemm {
  const void* w = nullptr;
  const void* x = nullptr;
  void* y = nullptr;
  const void* bias = nullptr;
  int m = 0, n = 0, k = 0;
  hipDataType ab_type = HIP_R_32F;
  hipDataType cd_type = HIP_R_32F;
  hipblasComputeType_t compute = HIPBLAS_COMPUTE_32F;
  std::int64_t ldx = 0, stride_x = 0;
  std::int64_t ldy = 0, stride_y = 0;
  int batches = 1;
  float alpha = 1.f;
  float beta = 0.f;
  std::uint32_t min_align = 0;
  void* workspace = nullptr;
  std::size_t workspace_bytes = 0;
  std::int64_t ldw = 0;
  std::int64_t stride_w = 0;
  bool trans_w = true;
  bool trans_x = false;
};

bool try_dense_gemm(const DenseGemm& g, hipStream_t stream);
void dense_gemm(const DenseGemm& g, hipStream_t stream);
void sm75_bf16_dense_gemm(const DenseGemm& g, hipStream_t stream);
void sgemm_rm(bool trans_a, bool trans_b, int m, int n, int k, float alpha, const float* a, int lda, const float* b,
              int ldb, float beta, float* c, int ldc, bool use_tf32, void* ws, std::size_t ws_bytes,
              hipStream_t stream);

}
