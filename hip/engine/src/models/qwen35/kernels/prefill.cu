#include "models/qwen35/kernels/ops.h"

#include "core/check.h"

#include <hip/hip_runtime.h>
#include <hipblaslt.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::qwen35::ops {
namespace {

constexpr int chunk = 64;
constexpr int width = 128;
constexpr int threads = 256;

void check_blas(hipblasStatus_t status, const char* operation) {
  if (status != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(operation) + ": hipBLASLt status " + std::to_string(int(status)));
}

// PyTorch's ROCm FP32 bmm uses hipBLASLt. Keep its row-major-to-column-major
// mapping so these products use the same accumulation order on gfx1151.
class BatchedProduct {
 public:
  BatchedProduct() = default;
  BatchedProduct(const BatchedProduct&) = delete;
  BatchedProduct& operator=(const BatchedProduct&) = delete;
  ~BatchedProduct() {
    if (out_) hipblasLtMatrixLayoutDestroy(out_);
    if (left_) hipblasLtMatrixLayoutDestroy(left_);
    if (right_) hipblasLtMatrixLayoutDestroy(right_);
    if (desc_) hipblasLtMatmulDescDestroy(desc_);
  }

  void init(hipblasLtHandle_t handle, hipblasLtMatmulPreference_t pref, int heads, int rows, int cols, int inner,
            bool trans_left, bool trans_right) {
    check_blas(hipblasLtMatmulDescCreate(&desc_, HIPBLAS_COMPUTE_32F, HIP_R_32F), "delta matmul descriptor");
    const auto a = trans_right ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    const auto b = trans_left ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    check_blas(hipblasLtMatmulDescSetAttribute(desc_, HIPBLASLT_MATMUL_DESC_TRANSA, &a, sizeof(a)), "delta transA");
    check_blas(hipblasLtMatmulDescSetAttribute(desc_, HIPBLASLT_MATMUL_DESC_TRANSB, &b, sizeof(b)), "delta transB");
    make_layout(right_, heads, trans_right ? inner : cols, trans_right ? cols : inner);
    make_layout(left_, heads, trans_left ? rows : inner, trans_left ? inner : rows);
    make_layout(out_, heads, cols, rows);
    int count = 0;
    hipblasLtMatmulHeuristicResult_t result{};
    check_blas(hipblasLtMatmulAlgoGetHeuristic(handle, desc_, right_, left_, out_, out_, pref, 1, &result, &count),
               "delta matmul algorithm");
    if (count == 0 || result.state != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error("qwen35: no FP32 hipBLASLt algorithm for the gated delta rule");
    algo_ = result.algo;
  }

  void run(hipblasLtHandle_t handle, const float* left, const float* right, float* out, hipStream_t stream) const {
    constexpr float one = 1, zero = 0;
    check_blas(hipblasLtMatmul(handle, desc_, &one, right, right_, left, left_, &zero, out, out_, out, out_,
                             &algo_, nullptr, 0, stream),
               "delta matmul");
  }

 private:
  static void make_layout(hipblasLtMatrixLayout_t& layout, int heads, int rows, int cols) {
    check_blas(hipblasLtMatrixLayoutCreate(&layout, HIP_R_32F, rows, cols, rows), "delta matrix layout");
    if (heads == 1) return;
    const std::int64_t stride = std::int64_t(rows) * cols;
    check_blas(hipblasLtMatrixLayoutSetAttribute(layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &heads, sizeof(heads)),
               "delta batch count");
    check_blas(hipblasLtMatrixLayoutSetAttribute(layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                              &stride, sizeof(stride)),
               "delta batch stride");
  }

  hipblasLtMatmulDesc_t desc_ = nullptr;
  hipblasLtMatrixLayout_t right_ = nullptr, left_ = nullptr, out_ = nullptr;
  hipblasLtMatmulAlgo_t algo_{};
};

struct DeltaProducts {
  hipblasLtHandle_t handle = nullptr;
  hipblasLtMatmulPreference_t pref = nullptr;
  BatchedProduct similarities, triangular, apply_state, update_state;
  int device = -1, heads = 0;

  DeltaProducts() = default;
  DeltaProducts(const DeltaProducts&) = delete;
  ~DeltaProducts() {
    if (pref) hipblasLtMatmulPreferenceDestroy(pref);
    if (handle) hipblasLtDestroy(handle);
  }

  void init(int new_device, int new_heads) {
    check_blas(hipblasLtCreate(&handle), "delta hipBLASLt handle");
    check_blas(hipblasLtMatmulPreferenceCreate(&pref), "delta hipBLASLt preference");
    similarities.init(handle, pref, new_heads, chunk, chunk, width, false, true);
    triangular.init(handle, pref, new_heads, chunk, width, chunk, false, false);
    apply_state.init(handle, pref, new_heads, chunk, width, width, false, false);
    update_state.init(handle, pref, new_heads, width, width, chunk, true, false);
    device = new_device;
    heads = new_heads;
  }
};

struct LinearProducts {
  using Shape = std::array<int, 5>;
  hipblasLtHandle_t handle = nullptr;
  hipblasLtMatmulPreference_t pref = nullptr;
  int device = -1;
  std::vector<std::pair<Shape, std::unique_ptr<BatchedProduct>>> plans;

  ~LinearProducts() {
    plans.clear();
    if (pref) hipblasLtMatmulPreferenceDestroy(pref);
    if (handle) hipblasLtDestroy(handle);
  }

  const BatchedProduct& get(const Shape& shape) {
    for (const auto& [key, plan] : plans)
      if (key == shape) return *plan;
    auto plan = std::make_unique<BatchedProduct>();
    const auto [rows, cols, inner, heads, trans_weight] = shape;
    plan->init(handle, pref, heads, rows, cols, inner, false, trans_weight != 0);
    if (plans.size() == 64) plans.clear();
    return *plans.emplace_back(shape, std::move(plan)).second;
  }
};

__global__ void prepare_chunk(const float* q, const float* k, const float* conv, const float* g, const float* beta,
                              int base, int valid, int conv_stride, int key_dim, int heads,
                              float* query, float* key, float* key_beta, float* value_beta, float* prefix) {
  const int head = blockIdx.x;
  const int tid = threadIdx.x;
  const int key_head = head / (heads / (key_dim / width));
  const std::size_t head_base = std::size_t(head) * chunk * width;
  for (int i = tid; i < chunk * width; i += blockDim.x) {
    const int row = i / width, col = i % width;
    const int token = base + row;
    const std::size_t ki = std::size_t(token) * key_dim + key_head * width + col;
    const std::size_t vi = std::size_t(token) * conv_stride + 2 * key_dim + head * width + col;
    const bool live = row < valid;
    const float b = live ? beta[std::size_t(token) * heads + head] : 0;
    const float kval = live ? k[ki] : 0;
    query[head_base + i] = live ? q[ki] : 0;
    key[head_base + i] = kval;
    key_beta[head_base + i] = kval * b;
    value_beta[head_base + i] = live ? conv[vi] * b : 0;
  }
  __shared__ float scan[chunk];
  if (tid < chunk)
    scan[tid] = tid < valid ? g[std::size_t(base + tid) * heads + head] : 0;
  __syncthreads();
  // The contiguous 64-value cumsum uses an inclusive Sklansky scan.
  for (int half = 1; half < chunk; half *= 2) {
    if (tid < chunk && (tid & half)) scan[tid] += scan[(tid & -half) - 1];
    __syncthreads();
  }
  if (tid < chunk) prefix[std::size_t(head) * chunk + tid] = scan[tid];
}

__global__ void solve_triangle(float* similarities, const float* prefix) {
#pragma clang fp contract(off)
  const int head = blockIdx.x, col = threadIdx.x;
  float* matrix = similarities + std::size_t(head) * chunk * chunk;
  const float* g = prefix + std::size_t(head) * chunk;
  for (int row = 0; row < chunk; ++row) {
    const int i = row * chunk + col;
    matrix[i] = col < row ? -(matrix[i] * expf(g[row] - g[col])) : 0;
  }
  __syncthreads();

  for (int row = 1; row < chunk; ++row) {
    float partial[4]{};
    if (col < row) {
      // Sum over the second-to-last dimension with four accumulators, as
      // torch.sum does on the contiguous product of row and submatrix.
      for (int r = 0; r < row; ++r)
        partial[r % 4] += matrix[row * chunk + r] * matrix[r * chunk + col];
    }
    __syncthreads();
    if (col < row) matrix[row * chunk + col] += ((partial[0] + partial[1]) + partial[2]) + partial[3];
    __syncthreads();
  }
  matrix[col * chunk + col] = 1;
}

__global__ void causal_decay(float* scores, const float* prefix) {
  float* head_scores = scores + std::size_t(blockIdx.x) * chunk * chunk;
  const float* g = prefix + std::size_t(blockIdx.x) * chunk;
  for (int i = threadIdx.x; i < chunk * chunk; i += blockDim.x) {
    const int row = i / chunk, col = i % chunk;
    head_scores[i] = col <= row ? head_scores[i] * expf(g[row] - g[col]) : 0;
  }
}

__global__ void weight_rows(const float* src, const float* prefix, bool to_chunk_end, float* out) {
  const std::size_t base = std::size_t(blockIdx.x) * chunk * width;
  const float* g = prefix + std::size_t(blockIdx.x) * chunk;
  for (int i = threadIdx.x; i < chunk * width; i += blockDim.x) {
    const float g_row = g[i / width];
    out[base + i] = src[base + i] * expf(to_chunk_end ? g[chunk - 1] - g_row : g_row);
  }
}

__global__ void subtract_prediction(float* value, const float* prediction) {
  const std::size_t base = std::size_t(blockIdx.x) * chunk * width;
  for (int i = threadIdx.x; i < chunk * width; i += blockDim.x) value[base + i] -= prediction[base + i];
}

__global__ void update_recurrent_state(float* state, const float* update, const float* prefix) {
#pragma clang fp contract(off)
  const std::size_t base = std::size_t(blockIdx.x) * width * width;
  const float decay = expf(prefix[std::size_t(blockIdx.x) * chunk + chunk - 1]);
  for (int i = threadIdx.x; i < width * width; i += blockDim.x) state[base + i] = state[base + i] * decay + update[base + i];
}

__global__ void write_result(const float* local, const float* inter, int start, int valid, int heads, float* out) {
  const int head = blockIdx.x;
  const std::size_t base = std::size_t(head) * chunk * width;
  for (int i = threadIdx.x; i < valid * width; i += blockDim.x) {
    const std::size_t dst = (std::size_t(start + i / width) * heads + head) * width + i % width;
    out[dst] = local[base + i] + (inter ? inter[base + i] : 0.0f);
  }
}

LinearProducts& linear_products() {
  int device = 0;
  CUDA_CHECK(hipGetDevice(&device));
  static thread_local std::unique_ptr<LinearProducts> products;
  if (!products || products->device != device) {
    auto staged = std::make_unique<LinearProducts>();
    check_blas(hipblasLtCreate(&staged->handle), "linear hipBLASLt handle");
    check_blas(hipblasLtMatmulPreferenceCreate(&staged->pref), "linear hipBLASLt preference");
    staged->device = device;
    products = std::move(staged);
  }
  return *products;
}

__global__ void transpose_qkv(const float* q, const float* k, const float* v, int rows, int heads, int kv_heads,
                              int dim, float* head_q, float* head_k, float* head_v) {
  const int head = blockIdx.y;
  const int kv_head = head / (heads / kv_heads);
  const int row = blockIdx.x;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    const auto src_q = (std::size_t(row) * heads + head) * dim + d;
    const auto src_kv = (std::size_t(row) * kv_heads + kv_head) * dim + d;
    const auto dst = (std::size_t(head) * rows + row) * dim + d;
    head_q[dst] = q[src_q];
    head_k[dst] = k[src_kv];
    head_v[dst] = v[src_kv];
  }
}

__global__ void causal_softmax(float* probs, int rows, float scale) {
  const int row = blockIdx.x;
  const int lane = threadIdx.x;
  float* scores = probs + (std::size_t(blockIdx.y) * rows + row) * rows;
  float max_score = -INFINITY;
  for (int col = lane; col <= row; col += 32) max_score = fmaxf(max_score, scores[col] * scale);
  for (int offset = 16; offset > 0; offset /= 2)
    max_score = fmaxf(max_score, __shfl_xor_sync(0xffffffffULL, max_score, offset));
  float sum = 0;
  for (int col = lane; col < rows; col += 32) {
    const float value = col <= row ? expf(scores[col] * scale - max_score) : 0;
    scores[col] = value;
    sum += value;
  }
  for (int offset = 16; offset > 0; offset /= 2)
    sum += __shfl_xor_sync(0xffffffffULL, sum, offset);
  for (int col = lane; col < rows; col += 32) scores[col] /= sum;
}

__global__ void transpose_heads(const float* src, int rows, int heads, int dim, float* out) {
  const int row = blockIdx.x, head = blockIdx.y;
  for (int d = threadIdx.x; d < dim; d += blockDim.x)
    out[(std::size_t(row) * heads + head) * dim + d] = src[(std::size_t(head) * rows + row) * dim + d];
}

}  // namespace

void linear_f32(const float* x, const float* weight, int rows, int cols, int inner, float* out, hipStream_t stream) {
  auto& products = linear_products();
  products.get({rows, cols, inner, 1, 1}).run(products.handle, x, weight, out, stream);
}

std::size_t causal_prefill_scratch_floats(int rows, int heads, int dim) {
  return std::size_t(heads) * rows * (3 * dim + rows);
}

void causal_prefill_f32(const float* q, const float* k, const float* v, int rows, int heads, int kv_heads, int dim,
                        float* out, float* scratch, hipStream_t stream) {
  const auto size = std::size_t(heads) * rows * dim;
  float* head_q = scratch;
  float* head_k = head_q + size;
  float* head_v = head_k + size;
  float* probs = head_v + size;
  const dim3 grid(rows, heads);
  transpose_qkv<<<grid, threads, 0, stream>>>(q, k, v, rows, heads, kv_heads, dim, head_q, head_k, head_v);
  auto& products = linear_products();
  products.get({rows, rows, dim, heads, 1}).run(products.handle, head_q, head_k, probs, stream);
  causal_softmax<<<grid, 32, 0, stream>>>(probs, rows, 1.0f / std::sqrt(float(dim)));
  products.get({rows, dim, rows, heads, 0}).run(products.handle, probs, head_v, head_q, stream);
  transpose_heads<<<grid, threads, 0, stream>>>(head_q, rows, heads, dim, out);
  CUDA_CHECK(hipGetLastError());
}

std::size_t gdn_prefill_scratch_floats(int tokens, int heads) {
  const int state = tokens > chunk ? 2 * width * width : 0;
  return std::size_t(heads) * (7 * chunk * width + chunk * chunk + chunk + state);
}

void gdn_prefill_f32(const float* q, const float* k, const float* conv, int conv_stride, const float* g,
                     const float* beta, int tokens, int key_dim, int heads, float* out, float* scratch,
                     hipStream_t stream) {
  if (tokens <= 0) return;
  int device = 0;
  CUDA_CHECK(hipGetDevice(&device));
  static thread_local std::unique_ptr<DeltaProducts> products;
  if (!products || products->device != device || products->heads != heads) {
    auto staged = std::make_unique<DeltaProducts>();
    staged->init(device, heads);
    products = std::move(staged);
  }
  const auto& p = *products;
  const auto vec_size = std::size_t(heads) * chunk * width;
  float* query = scratch;
  float* key = query + vec_size;
  float* key_beta = key + vec_size;
  float* weighted = key_beta + vec_size;
  float* value = weighted + vec_size;
  float* cum_key = value + vec_size;
  float* local = cum_key + vec_size;
  float* scores = local + vec_size;
  float* prefix = scores + std::size_t(heads) * chunk * chunk;
  float* state = prefix + std::size_t(heads) * chunk;
  const auto state_size = std::size_t(heads) * width * width;
  float* update = tokens > chunk ? state + state_size : nullptr;
  if (tokens > chunk) CUDA_CHECK(hipMemsetAsync(state, 0, state_size * sizeof(float), stream));

  for (int start = 0; start < tokens; start += chunk) {
    const int valid = std::min(chunk, tokens - start);
    prepare_chunk<<<heads, threads, 0, stream>>>(q, k, conv, g, beta, start, valid, conv_stride, key_dim, heads,
                                                query, key, key_beta, weighted, prefix);
    p.similarities.run(p.handle, key_beta, key, scores, stream);
    solve_triangle<<<heads, chunk, 0, stream>>>(scores, prefix);
    p.triangular.run(p.handle, scores, weighted, value, stream);
    if (start > 0) {
      weight_rows<<<heads, threads, 0, stream>>>(key_beta, prefix, false, weighted);
      p.triangular.run(p.handle, scores, weighted, cum_key, stream);
      p.apply_state.run(p.handle, cum_key, state, local, stream);
      subtract_prediction<<<heads, threads, 0, stream>>>(value, local);
      weight_rows<<<heads, threads, 0, stream>>>(query, prefix, false, weighted);
      p.apply_state.run(p.handle, weighted, state, cum_key, stream);
    }
    p.similarities.run(p.handle, query, key, scores, stream);
    causal_decay<<<heads, threads, 0, stream>>>(scores, prefix);
    p.triangular.run(p.handle, scores, value, local, stream);
    write_result<<<heads, threads, 0, stream>>>(local, start > 0 ? cum_key : nullptr, start, valid, heads, out);
    if (start + chunk < tokens) {
      weight_rows<<<heads, threads, 0, stream>>>(key, prefix, true, weighted);
      p.update_state.run(p.handle, weighted, value, update, stream);
      update_recurrent_state<<<heads, threads, 0, stream>>>(state, update, prefix);
    }
    CUDA_CHECK(hipGetLastError());
  }
}

}  // namespace tela::qwen35::ops
