// RiverFlash HIP Spark exact attention for gfx1151 (RDNA 3.5).
//
// Implements the upstream mma_int8 Spark semantics without CUDA/PTX:
//   * QK int8 dot products (rocWMMA int8 -> int32, exact)
//   * uint8 P quantization with log2(255) reference and per-tile rescaling
//   * PV accumulation of uint8 P times int8 V (bf16 rocWMMA; both integer code
//     ranges are exactly representable in bf16 and the fp32 accumulator is
//     exact for the resulting integer sums)
//   * sparse query tiles: selected key tiles + summary groups for unrouted
//     video keys; dense-suffix query tiles: all key tiles.
#include "hip/hip_runtime.h"
#include "kernels/attn/spark/buffers.h"
#include "kernels/attn/spark/layout.cuh"

#include "core/check.h"
#include "core/math.h"

#include <hip/hip_bf16.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <rocwmma.hpp>

#include <cstdint>
#include <stdexcept>

namespace tela::attn::spark {
namespace {

using namespace rocwmma;

struct ExactArgs {
  const std::int8_t* q;
  const float* q_scale;
  const std::int8_t* k;
  const float2* k_scale;
  const std::int8_t* v_t;
  const float* v_scale;
  const std::uint16_t* keys;
  const std::int32_t* key_count;
  const std::int8_t* summary_k;
  const float2* summary_scale;
  const std::int8_t* summary_v;
  const std::uint32_t* unrouted;
  const std::int32_t* query_permutation;
  const std::int32_t* order;
  __hip_bfloat16* out;
  int video_tokens, queries, rows, heads, out_heads, tiles, padded, sink_first, topk, groups;
};

constexpr int kAttnThreads = 128;
constexpr int kWarps = kAttnThreads / 32;
constexpr float kLog2MaxU8 = 7.99435344f;  // log2(255)

struct Shared {
  __align__(16) unsigned char region_a[tile * head_dim];  // Q int8 / K int8 / P bf16
  __align__(16) union {
    std::int32_t score[tile][tile];
    hip_bfloat16 v[head_dim][tile];
  } region_b;
  float qscale[tile];
  float kscale[tile];
  float koff[tile];
  float state_m[tile];
  float state_l[tile];
  float state_c[tile];
  float alpha[tile];
  float tmp_bmax[tile];
  unsigned char tmp_has[tile];
  int warp_active[kWarps];
};

__global__ void __launch_bounds__(kAttnThreads, 2)
    spark_exact_kernel(const ExactArgs pm) {
  __shared__ Shared sh;
  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h = int(blockIdx.y);
  const int qb = int(blockIdx.x);
  const int qbase = qb * tile;
  const int row_base = warp * 16;
  const int rows = pm.rows;

  auto* q_smem = reinterpret_cast<std::int8_t(*)[head_dim]>(sh.region_a);
  auto* k_smem = reinterpret_cast<std::int8_t(*)[head_dim]>(sh.region_a);
  auto* p_smem = reinterpret_cast<hip_bfloat16(*)[tile]>(sh.region_a);

  // Stage the query tile once (clamping padded query rows to the last valid
  // row, matching upstream load_q_frags), then load Q fragments into registers
  // and recycle region_a for K/P staging.
  {
    const int qr = tid & (tile - 1);
    const int half = tid >> 6;
    const int qpos = qbase + qr;
    const int row_idx = qpos < rows ? qpos : rows - 1;
    const std::int8_t* src = pm.q + (std::size_t(h) * rows + row_idx) * head_dim + half * 64;
    std::int8_t* dst = &q_smem[qr][half * 64];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
    if (tid < tile) {
      const int r = qbase + tid;
      const int idx = r < rows ? r : rows - 1;
      sh.qscale[tid] = pm.q_scale[std::size_t(h) * rows + idx];
      sh.state_m[tid] = k_neg;
      sh.state_l[tid] = 0.f;
      sh.state_c[tid] = k_neg;
    }
  }
  __syncthreads();

  fragment<matrix_a, 16, 16, 16, rocwmma::int8_t, row_major> qf[8];
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) load_matrix_sync(qf[kk], &q_smem[warp * 16][kk * 16], head_dim);
  __syncthreads();  // all warps have loaded qf; region_a may now be reused

  fragment<accumulator, 16, 16, 16, float> o[8];
#pragma unroll
  for (int n = 0; n < 8; ++n) fill_fragment(o[n], 0.f);

  auto stage_k = [&](int kind, int arg, std::uint64_t mask) {
    const int s = tid & (tile - 1);
    const int half = tid >> 6;
    const int p = slot_of(s);
    bool live = true;
    const std::int8_t* src = nullptr;
    if (kind == 0) {
      src = pm.k + ((std::size_t(h) * pm.tiles + arg) * tile + p) * head_dim + half * 64;
    } else {
      live = ((mask >> s) & 1ull) != 0ull && (arg * tile + s) < pm.tiles;
      if (live) {
        src = pm.summary_k + (std::size_t(h) * pm.padded + arg * tile + p) * head_dim + half * 64;
      }
    }
    std::int8_t* dst = &k_smem[s][half * 64];
    if (src) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
        reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) reinterpret_cast<uint4*>(dst)[i] = make_uint4(0, 0, 0, 0);
    }
    if (half == 0) {
      if (kind == 0) {
        const float2 sc = pm.k_scale[(std::size_t(h) * pm.tiles + arg) * tile + p];
        sh.kscale[s] = sc.x;
        sh.koff[s] = sc.y;
      } else if (live) {
        const float2 sc = pm.summary_scale[std::size_t(h) * pm.padded + arg * tile + p];
        sh.kscale[s] = sc.x;
        sh.koff[s] = sc.y;
      } else {
        sh.kscale[s] = 0.f;
        sh.koff[s] = k_neg;
      }
    }
  };

  auto stage_v = [&](int kind, int arg) {
    const int dim = tid;
    const std::int8_t* src;
    if (kind == 0) {
      src = pm.v_t + ((std::size_t(h) * pm.tiles + arg) * head_dim + dim) * tile;
    } else {
      src = pm.summary_v + ((std::size_t(h) * pm.groups + arg) * head_dim + dim) * tile;
    }
    hip_bfloat16* dst = sh.region_b.v[dim];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 raw = reinterpret_cast<const uint4*>(src)[i];
      const signed char* bytes = reinterpret_cast<const signed char*>(&raw);
#pragma unroll
      for (int j = 0; j < 16; ++j) dst[i * 16 + j] = hip_bfloat16(float(int(bytes[j])));
    }
  };

  auto score_of = [&](int qr, int k, float qsc) -> float {
    const float d = float(sh.region_b.score[qr][k]);
    const float sc = qsc * sh.kscale[k];
    return fmaf(d, sc, sh.koff[k]);
  };

  auto process_tile = [&](int kind, int arg, std::uint64_t mask, bool guarded) {
    stage_k(kind, arg, mask);
    __syncthreads();

    // QK: 16 query rows x 64 keys per warp (4 N tiles of 16 keys).
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      fragment<accumulator, 16, 16, 16, std::int32_t> acc;
      fill_fragment(acc, 0);
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        fragment<matrix_b, 16, 16, 16, rocwmma::int8_t, col_major> kf;
        load_matrix_sync(kf, &k_smem[n * 16][kk * 16], head_dim);
        mma_sync(acc, qf[kk], kf, acc);
      }
      store_matrix_sync(&sh.region_b.score[warp * 16][n * 16], acc, tile, mem_row_major);
    }
    __syncthreads();

    bool warp_active = false;
    // First pass: per-row tile max / has and PV-skip decision.
    for (int r = 0; r < 16; ++r) {
      const int qr = row_base + r;
      const float qsc = sh.qscale[qr] * k_scale_log2;
      const float m_cur = sh.state_m[qr];
      // Upstream initializes bmax to m_r - 20 in both paths (also for the
      // guarded summary path, where has starts false). This bounds per-tile
      // c_r rescaling to <= 2^20 and avoids overflow on low summary scores.
      float bmax_lane = m_cur - 20.f;
      bool has_lane = !guarded;
      const int k0 = 2 * lane;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int k = k0 + j;
        if (guarded && (((mask >> k) & 1ull) == 0ull)) continue;
        const float s = score_of(qr, k, qsc);
        if (!guarded) {
          bmax_lane = fmaxf(bmax_lane, s);
        } else if (s > k_masked) {
          bmax_lane = fmaxf(bmax_lane, s);
          has_lane = true;
        }
      }
      float bmax = bmax_lane;
      int hi = has_lane ? 1 : 0;
#pragma unroll
      for (int off = 16; off; off >>= 1) {
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffULL, bmax, off));
        hi |= __shfl_xor_sync(0xffffffffULL, hi, off);
      }
      const bool has = hi != 0;
      const bool need = (!guarded || has) && (bmax > m_cur + k_pv_tau);
      if (lane == 0) {
        sh.tmp_bmax[qr] = bmax;
        sh.tmp_has[qr] = has ? 1 : 0;
      }
      if (need) warp_active = true;
    }
    if (lane == 0) sh.warp_active[warp] = warp_active ? 1 : 0;
    __syncwarp();

    // Second pass: quantize P to uint8 (stored as bf16 for rocWMMA), update
    // running scales and denominator for active warps only.
    if (warp_active) {
      for (int r = 0; r < 16; ++r) {
        const int qr = row_base + r;
        const float qsc = sh.qscale[qr] * k_scale_log2;
        const float m_cur = sh.state_m[qr];
        const float l_cur = sh.state_l[qr];
        const float c_cur = sh.state_c[qr];
        const bool has = sh.tmp_has[qr] != 0;
        float bmax = sh.tmp_bmax[qr];
        if (guarded && !has) bmax = c_cur;
        const float alpha = exp2f(c_cur - bmax);
        const float m_new = fmaxf(m_cur, bmax);
        const float ref = (guarded && !has) ? -3.0e38f : (kLog2MaxU8 - bmax);
        uint32_t sumq = 0;
        float qv[2] = {0.f, 0.f};
        const int k0 = 2 * lane;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int k = k0 + j;
          if (guarded && (((mask >> k) & 1ull) == 0ull)) continue;
          const float s = score_of(qr, k, qsc);
          const float e = exp2f(s + ref);
          int qi = __float2int_rn(e);
          qi = max(0, min(255, qi));
          sumq += uint32_t(qi);
          qv[j] = float(qi);
        }
        const __hip_bfloat162 pair = __floats2bfloat162_rn(qv[0], qv[1]);
        *reinterpret_cast<std::uint32_t*>(&p_smem[qr][k0]) = *reinterpret_cast<const std::uint32_t*>(&pair);
        uint32_t li = sumq;
#pragma unroll
        for (int off = 16; off; off >>= 1) li += __shfl_xor_sync(0xffffffffULL, li, off);
        const float l_new = fmaf(l_cur, alpha, float(li));
        if (lane == 0) {
          sh.alpha[qr] = alpha;
          sh.state_m[qr] = m_new;
          sh.state_c[qr] = bmax;
          sh.state_l[qr] = l_new;
        }
      }
    }
    __syncthreads();  // softmax done; scores no longer needed

    bool block_active = false;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) block_active |= sh.warp_active[w] != 0;
    if (block_active) {
      stage_v(kind, arg);
      __syncthreads();
      if (warp_active) {
        const int half = lane >> 4;
        const int col = lane & 15;
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int row = 2 * i + half;
            o[n][i] *= sh.alpha[row_base + row];
          }
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
          fragment<matrix_a, 16, 16, 16, hip_bfloat16, row_major> pf;
          load_matrix_sync(pf, &p_smem[row_base][kc * 16], tile);
#pragma unroll
          for (int n = 0; n < 8; ++n) {
            fragment<matrix_b, 16, 16, 16, hip_bfloat16, col_major> vf;
            load_matrix_sync(vf, &sh.region_b.v[n * 16][kc * 16], tile);
            mma_sync(o[n], pf, vf, o[n]);
          }
        }
      }
      __syncthreads();
    }
  };

  const bool dense_query = qb >= pm.sink_first;
  if (dense_query) {
    for (int kb = 0; kb < pm.tiles; ++kb) process_tile(0, kb, 0ull, false);
  } else {
    const std::uint16_t* my_keys = pm.keys + (std::size_t(h) * pm.tiles + qb) * pm.tiles;
    const int n_keys = pm.key_count[std::size_t(h) * pm.tiles + qb];
    for (int ki = 0; ki < n_keys; ++ki) {
      process_tile(0, int(my_keys[ki]), 0ull, false);
    }
    const int words = (pm.tiles + 31) >> 5;
    const std::uint32_t* my_bits = pm.unrouted + (std::size_t(h) * pm.tiles + qb) * words;
    for (int g = 0; g < pm.groups; ++g) {
      const std::uint32_t b0 = (2 * g < words) ? my_bits[2 * g] : 0u;
      const std::uint32_t b1 = (2 * g + 1 < words) ? my_bits[2 * g + 1] : 0u;
      const std::uint64_t mask = std::uint64_t(b0) | (std::uint64_t(b1) << 32);
      if (mask == 0ull) continue;
      process_tile(1, g, mask, true);
    }
  }

  // Epilogue: write active query rows back to original row/head layout.
  const int half = lane >> 4;
  const int col = lane & 15;
#pragma unroll
  for (int n = 0; n < 8; ++n) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int qr = row_base + 2 * i + half;
      const int qpos = qbase + qr;
      if (qpos >= rows) continue;
      const int e = map_row(qpos, pm.query_permutation, pm.order, rows, pm.video_tokens, h);
      if (e < 0 || e >= pm.queries) continue;
      const float inv = 1.0f / fmaxf(sh.state_l[qr], 1e-30f);
      const float y = o[n][i] * inv * pm.v_scale[std::size_t(h) * head_dim + n * 16 + col];
      pm.out[(std::size_t(e) * pm.out_heads + h) * head_dim + n * 16 + col] = __float2bfloat16_rn(y);
    }
  }
}

#if !defined(TELA_HAVE_SM120_ARCH)
void run_spark_fp4_120a(const Source&, const Dims&, const std::int32_t*, const std::int32_t*, const std::int32_t*,
                        const Buffers&, __hip_bfloat16*, Fp4PvMode, hipStream_t, int) {
  throw std::runtime_error("Spark mma_fp4 is not supported on gfx1151; use --quant attn=int8");
}
void run_exact_fp4_from_int8_120a(const Dims&, const std::int32_t*, const std::int32_t*, const Buffers&,
                                  __hip_bfloat16*, Fp4PvMode, hipStream_t, bool, int) {
  throw std::runtime_error("Spark mma_fp4 is not supported on gfx1151; use --quant attn=int8");
}
#endif

}  // namespace

void run_exact(const Dims& dims, const std::int32_t* query_permutation, const std::int32_t* order, const Buffers& b,
               __hip_bfloat16* out, Path path, hipStream_t stream, bool v_already_fp8, int out_heads) {
  (void)v_already_fp8;
  if (path == Path::mma_fp8)
    throw std::runtime_error("Spark mma_fp8 is not supported on gfx1151; use --quant attn=int8");
  if (path == Path::mma_fp4)
    throw std::runtime_error("Spark mma_fp4 is not supported on gfx1151; use --quant attn=int8");
  const int eff_out_heads = out_heads > 0 ? out_heads : dims.heads;
  const ExactArgs pm{b.q, b.q_scale, b.k, b.k_scale, b.v_t, b.v_scale, b.keys, b.key_count,
                     b.summary_k, b.summary_scale, b.summary_v, b.unrouted, query_permutation, order,
                     out, dims.video_tokens, dims.queries, dims.rows, dims.heads, eff_out_heads, dims.tiles,
                     dims.padded, dims.sink_first, dims.topk, dims.padded / tile};
  const dim3 grid{static_cast<unsigned>(dims.tiles), static_cast<unsigned>(dims.heads)};
  spark_exact_kernel<<<grid, kAttnThreads, 0, stream>>>(pm);
  CUDA_CHECK(hipGetLastError());
}

}  // namespace tela::attn::spark
