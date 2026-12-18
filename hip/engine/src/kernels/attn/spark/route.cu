#include "hip/hip_runtime.h"
#include "kernels/attn/spark/buffers.h"
#include "kernels/attn/spark/layout.cuh"

#include "core/check.h"
#include "core/math.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <rocwmma.hpp>

namespace tela::attn::spark {
namespace {

constexpr int score_threads = 128;
constexpr int select_threads = 256, select_warps = select_threads / 32;
constexpr int cached_codes_max = 2048;

// Query-tile centroid x key-tile pooled-K scores. Both operands use the same
// physical dim permutation, so the integer dot product over physical columns is
// identical to the upstream permuted QK product. 128 threads = 4 warps, one
// 16-query tile per warp, 16 key tiles per rocWMMA step.
__global__ void __launch_bounds__(score_threads)
    score_keys(const std::int8_t* __restrict__ centroid, const float* __restrict__ centroid_scale,
               const std::int8_t* __restrict__ pool_k, const float* __restrict__ pool_scale,
               std::uint16_t* __restrict__ keys, int tiles, int padded, int sink_first) {
  using namespace rocwmma;
  __shared__ std::int32_t s_out[4][256];
  const int tid = int(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int h = int(blockIdx.y);
  const int q_base = int(blockIdx.x) * tile;
  const int q0 = q_base + warp * 16;
  const int q_safe = min(q0, sink_first - 1);
  const int width = head_dim;

  fragment<matrix_a, 16, 16, 32, rocwmma::int8_t, row_major> qa[4];
  const rocwmma::int8_t* qrow = reinterpret_cast<const rocwmma::int8_t*>(
      centroid + (std::size_t(h) * tiles + q_safe) * width);
#pragma unroll
  for (int kc = 0; kc < 4; ++kc) load_matrix_sync(qa[kc], qrow + kc * 32, width);

  auto qsc = [&](int r) -> float {
    const int q = q0 + r;
    return q < tiles ? centroid_scale[std::size_t(h) * tiles + q] * k_scale_log2 : 0.f;
  };

  for (int kb = 0; kb < tiles; kb += 16) {
    const int krow = min(kb, padded - 1);
    const rocwmma::int8_t* prow = reinterpret_cast<const rocwmma::int8_t*>(
        pool_k + (std::size_t(h) * padded + krow) * width);
    fragment<accumulator, 16, 16, 32, std::int32_t> acc;
    fill_fragment(acc, 0);
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
      fragment<matrix_b, 16, 16, 32, rocwmma::int8_t, col_major> kb_f;
      load_matrix_sync(kb_f, prow + kc * 32, width);
      mma_sync(acc, qa[kc], kb_f, acc);
    }
    store_matrix_sync(s_out[warp], acc, 16, mem_row_major);
    __syncwarp();
    if (q0 >= sink_first) continue;
#pragma unroll
    for (int idx = lane; idx < 256; idx += 32) {
      const int r = idx >> 4, c = idx & 15;
      const int q = q0 + r, k = kb + c;
      if (q >= sink_first || k >= sink_first) continue;
      const float score = static_cast<float>(s_out[warp][idx]) * qsc(r) *
                          pool_scale[std::size_t(h) * padded + k];
      const __half hs = __float2half_rn(score);
      keys[(std::size_t(h) * tiles + q) * tiles + k] = *reinterpret_cast<const std::uint16_t*>(&hs);
    }
    __syncwarp();
  }
}

__device__ __forceinline__ std::uint16_t ordered(std::uint16_t u) {
  return (u & 0x8000u) ? std::uint16_t(~u) : std::uint16_t(u ^ 0x8000u);
}

__global__ void select_keys(std::uint16_t* keys, std::int32_t* key_count, std::uint32_t* unrouted, int tiles, int topk,
                            int sink_first) {
  __shared__ std::uint16_t s_codes[cached_codes_max];
  __shared__ std::uint32_t hist[256];
  __shared__ int warp_counts[select_warps];
  __shared__ int selected_hi, greater_hi, threshold_code;
  const int qb = int(blockIdx.x), h = int(blockIdx.y), tid = int(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const std::size_t qs = std::size_t(h) * tiles + qb;
  const int words = (tiles + 31) >> 5;
  std::uint16_t* out = keys + qs * tiles;
  const bool is_dense = qb >= sink_first;

  if (is_dense) {
    for (int kb = tid; kb < tiles; kb += select_threads) out[kb] = std::uint16_t(kb);
    for (int w = tid; w < words; w += select_threads) unrouted[qs * words + w] = 0u;
    if (tid == 0) key_count[qs] = tiles;
    return;
  }

  const std::uint16_t* scores = keys + qs * tiles;
  const bool cached = sink_first <= cached_codes_max;
  if (cached) {
    for (int kb = tid; kb < sink_first; kb += select_threads) s_codes[kb] = ordered(scores[kb]);
  }
  hist[tid] = 0u;
  __syncthreads();

  auto get_code = [&](int kb) { return cached ? s_codes[kb] : ordered(scores[kb]); };

  for (int kb = tid; kb < sink_first; kb += select_threads) atomicAdd(&hist[get_code(kb) >> 8], 1u);
  __syncthreads();

  auto find_bin = [&](int base_above, auto on_hit) {
    const int bin = 255 - tid;
    const int n = int(hist[bin]);
    int incl = n;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int up = __shfl_up_sync(0xffffffffULL, incl, off);
      if (lane >= off) incl += up;
    }
    if (lane == 31) warp_counts[warp] = incl;
    __syncthreads();
    if (warp == 0) {
      int wt = lane < select_warps ? warp_counts[lane] : 0;
#pragma unroll
      for (int off = 1; off < select_warps; off <<= 1) {
        const int up = __shfl_up_sync(0xffffffffULL, wt, off);
        if (lane >= off) wt += up;
      }
      if (lane < select_warps) warp_counts[lane] = wt;
    }
    __syncthreads();
    const int after = base_above + (warp > 0 ? warp_counts[warp - 1] : 0) + incl;
    const int before = after - n;
    if (before < topk && after >= topk) on_hit(bin, before);
  };
  if (tid == 0) selected_hi = 0, greater_hi = 0;
  __syncthreads();
  find_bin(0, [&](int bin, int before) {
    selected_hi = bin;
    greater_hi = before;
  });
  __syncthreads();
  hist[tid] = 0u;
  __syncthreads();
  for (int kb = tid; kb < sink_first; kb += select_threads) {
    const std::uint16_t code = get_code(kb);
    if ((code >> 8) == selected_hi) atomicAdd(&hist[code & 255], 1u);
  }
  __syncthreads();
  const int hi_above = greater_hi;
  if (tid == 0) threshold_code = selected_hi << 8;
  __syncthreads();
  find_bin(hi_above, [&](int bin, int before) {
    threshold_code = (selected_hi << 8) | bin;
    greater_hi = before;
  });
  __syncthreads();

  const int ties_left = max(0, topk - greater_hi);
  const int thresh = threshold_code;
  int ties_before = 0, out_offset = 0;
  for (int chunk_base = 0; chunk_base < tiles; chunk_base += select_threads) {
    const int kb = chunk_base + tid;
    const int code = kb < sink_first ? int(get_code(kb)) : 0;
    const bool is_gt = kb < tiles && (kb >= sink_first || code > thresh);
    const bool is_eq = kb < sink_first && code == thresh;

    const uint32_t eq_mask = __ballot_sync(0xffffffffULL, is_eq);
    const int eq_lane = __popc(eq_mask & ((1u << lane) - 1u));
    if (lane == 0) warp_counts[warp] = __popc(eq_mask);
    __syncthreads();
    int eq_base = 0, eq_total = 0;
#pragma unroll
    for (int w = 0; w < select_warps; ++w) {
      if (w < warp) eq_base += warp_counts[w];
      eq_total += warp_counts[w];
    }
    const bool is_exact = kb < tiles && (is_gt || (is_eq && (ties_before + eq_base + eq_lane < ties_left)));
    ties_before += eq_total;

    const uint32_t un_mask = __ballot_sync(0xffffffffULL, kb < tiles && !is_exact);
    if (lane == 0 && chunk_base + warp * 32 < tiles) unrouted[qs * words + (chunk_base >> 5) + warp] = un_mask;
    __syncthreads();

    const uint32_t ex_mask = __ballot_sync(0xffffffffULL, is_exact);
    const int ex_lane = __popc(ex_mask & ((1u << lane) - 1u));
    if (lane == 0) warp_counts[warp] = __popc(ex_mask);
    __syncthreads();
    int ex_base = 0, ex_total = 0;
#pragma unroll
    for (int w = 0; w < select_warps; ++w) {
      if (w < warp) ex_base += warp_counts[w];
      ex_total += warp_counts[w];
    }
    if (is_exact) out[out_offset + ex_base + ex_lane] = std::uint16_t(kb);
    out_offset += ex_total;
    __syncthreads();
  }
  if (tid == 0) key_count[qs] = out_offset;
}

}  // namespace

void route(const Dims& dims, const Buffers& b, hipStream_t stream) {
  if (dims.sink_first > 0) {
    score_keys<<<dim3(div_up(dims.sink_first, tile), dims.heads), score_threads, 0, stream>>>(
        b.centroid, b.centroid_scale, b.pool_k, b.pool_scale, b.keys, dims.tiles, dims.padded, dims.sink_first);
    CUDA_CHECK(hipGetLastError());
  }
  select_keys<<<dim3(dims.tiles, dims.heads), select_threads, 0, stream>>>(
      b.keys, b.key_count, b.unrouted, dims.tiles, dims.topk, dims.sink_first);
  CUDA_CHECK(hipGetLastError());
}

}
