// Groupwise INT8 GEMM: C[m,n] = sum_g a_scale[m,g] * b_scale[n,g] * dot(A[m,g], B[n,g]).
// A and B are int8 [rows, K] row-major; B is the transposed weight matrix.
// This is the correctness path for H3 INT8 ConvRot. Wave32, one output per lane.
#include "backend.h"

namespace riverflash::hip {
namespace {

__global__ void i8_groupwise_kernel(const std::int8_t* __restrict__ a,
                                    const float* __restrict__ a_scale,
                                    const std::int8_t* __restrict__ b,
                                    const float* __restrict__ b_scale,
                                    float* __restrict__ c,
                                    int m, int n, int k, int group) {
  const int col = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int row = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
  if (row >= m || col >= n) return;

  const int groups = k / group;
  const std::int8_t* ar = a + static_cast<std::size_t>(row) * k;
  const std::int8_t* br = b + static_cast<std::size_t>(col) * k;
  const float* as = a_scale + static_cast<std::size_t>(row) * groups;
  const float* bs = b_scale + static_cast<std::size_t>(col) * groups;

  float acc = 0.0f;
  for (int g = 0; g < groups; ++g) {
    const std::int8_t* ap = ar + static_cast<std::size_t>(g) * group;
    const std::int8_t* bp = br + static_cast<std::size_t>(g) * group;
    std::int32_t dot = 0;
    for (int t = 0; t < group; ++t) {
      dot += static_cast<std::int32_t>(ap[t]) * static_cast<std::int32_t>(bp[t]);
    }
    acc += static_cast<float>(dot) * as[g] * bs[g];
  }
  c[static_cast<std::size_t>(row) * n + col] = acc;
}

}  // namespace

void i8_groupwise_gemm(const std::int8_t* a, const float* a_scale,
                       const std::int8_t* b, const float* b_scale,
                       float* c, int m, int n, int k, int group,
                       hipStream_t stream) {
  const dim3 block(16, 16);
  const dim3 grid((n + 15) / 16, (m + 15) / 16);
  i8_groupwise_kernel<<<grid, block, 0, stream>>>(a, a_scale, b, b_scale, c, m, n, k, group);
}

}  // namespace riverflash::hip
