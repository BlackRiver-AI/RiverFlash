// RiverFlash HIP 2D-window flash attention for RelayVSR (DiT and Flash VAE).
//
// Native gfx1151 rocWMMA bf16 implementation of the upstream window2d::Args contract:
// per-query rectangular windows (clamped or clipped), multiple K/V planes with independent
// window sizes and GQA head mapping. Four warps cooperate on an 8x8 spatial query block
// (each warp owns one 4x4=16-row rocWMMA tile); K/V tiles are staged once in shared memory
// for the block. Output layout matches the upstream kernel exactly.
#include "hip/hip_runtime.h"
#include "kernels/attn/window2d.h"

#include "core/check.h"
#include "kernels/common/launch.cuh"

#include <hip/hip_bf16.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <rocwmma.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

namespace tela::attn::window2d {
namespace {

using namespace rocwmma;

constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kTileQ = 8;      // block spatial query tile (8x8)
constexpr int kWarpQ = 4;      // per-warp spatial query tile (4x4 = 16 rows)
constexpr int kTileK = 16;     // keys per rocWMMA score tile
constexpr float kLog2E = 1.4426950408889634f;

__device__ __forceinline__ float warp_max16(float v) {
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffULL, v, off));
  return v;
}

__device__ __forceinline__ float warp_sum16(float v) {
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffULL, v, off);
  return v;
}

struct Box {
  int lo_y, hi_y, lo_x, hi_x;
};

__device__ __forceinline__ Box query_box(int qy, int qx, int H, int W, int raw_wh, int raw_ww, bool clamp) {
  const int wh = clamp ? min(raw_wh, H) : raw_wh;
  const int ww = clamp ? min(raw_ww, W) : raw_ww;
  const int half_h = wh >> 1;
  const int half_w = ww >> 1;
  int lo_y, lo_x, hi_y, hi_x;
  if (clamp) {
    lo_y = max(0, min(qy - half_h, H - wh));
    lo_x = max(0, min(qx - half_w, W - ww));
    hi_y = min(H, lo_y + wh);
    hi_x = min(W, lo_x + ww);
  } else {
    lo_y = max(0, qy - half_h);
    lo_x = max(0, qx - half_w);
    hi_y = min(H, qy - half_h + wh);
    hi_x = min(W, qx - half_w + ww);
  }
  return Box{lo_y, hi_y, lo_x, hi_x};
}

template <int D>
struct __align__(16) WindowSmem {
  hip_bfloat16 k[kTileK][D];
  hip_bfloat16 v[kTileK][D];
  hip_bfloat16 q[kWarps][16][D];
  hip_bfloat16 p[kWarps][16][kTileK];
};

// One block: one 8x8 spatial query tile, one query head. Each of the four warps computes a
// 4x4 query subtile (16 rows) against the shared 8x8 block's union key box per plane.
template <int D>
__global__ void __launch_bounds__(kThreads)
window2d_kernel(Args a, float scale) {
  static_assert(D == 64 || D == 128);
  __shared__ WindowSmem<D> sm;

  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int half = lane >> 4;
  const int col = lane & 15;
  const int H = a.height;
  const int W = a.width;
  const int Hq = a.q_heads;
  const int Hkv = a.kv_heads;
  const int gqa = Hq / Hkv;
  const int tile_y = int(blockIdx.y) * kTileQ;
  const int tile_x = int(blockIdx.x) * kTileQ;
  const int z = int(blockIdx.z);
  const int t_idx = z / Hq;
  const int q_head = z - t_idx * Hq;
  const int kv_head = q_head / gqa;
  if (t_idx >= a.t_q) return;

  const int q_row_stride = Hq * D;
  const int kv_row_stride = Hkv * D;
  const std::size_t plane_elems = std::size_t(H) * W * kv_row_stride;
  const std::size_t q_plane_elems = std::size_t(H) * W * q_row_stride;
  const __hip_bfloat16* q_plane = a.q + std::size_t(t_idx) * q_plane_elems;

  // Load this warp's 4x4 query rows into shared memory (zero for out-of-bounds rows).
  const int wy0 = tile_y + ((warp >> 1) * kWarpQ);
  const int wx0 = tile_x + ((warp & 1) * kWarpQ);
  constexpr int kVecsPerRow = D / 8;  // uint4 = 8 bf16
  constexpr int kWarpVecs = 16 * kVecsPerRow;
  for (int v = lane; v < kWarpVecs; v += 32) {
    const int r = v / kVecsPerRow;
    const int chunk = v - r * kVecsPerRow;
    const int dy = r >> 2, dx = r & 3;
    const int qy = wy0 + dy, qx = wx0 + dx;
    uint4 data = make_uint4(0u, 0u, 0u, 0u);
    if (qy < H && qx < W) {
      const __hip_bfloat16* src = q_plane + (std::size_t(qy) * W + qx) * q_row_stride +
                                  std::size_t(q_head) * D + chunk * 8;
      data = *reinterpret_cast<const uint4*>(src);
    }
    *reinterpret_cast<uint4*>(&sm.q[warp][r][chunk * 8]) = data;
  }
  __syncwarp();

  // Preload Q fragments for this warp (16 rows x D).
  constexpr int kKIter = D / 16;
  fragment<matrix_a, 16, 16, 16, hip_bfloat16, row_major> qf[kKIter];
#pragma unroll
  for (int kk = 0; kk < kKIter; ++kk) {
    load_matrix_sync(qf[kk], reinterpret_cast<const hip_bfloat16*>(&sm.q[warp][0][kk * 16]), D);
  }

  constexpr int kOTiles = D / 16;
  fragment<accumulator, 16, 16, 16, float> o[kOTiles];
#pragma unroll
  for (int n = 0; n < kOTiles; ++n) fill_fragment(o[n], 0.0f);
  float m[8], l[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) { m[i] = -INFINITY; l[i] = 0.0f; }

  // Which planes this query frame attends to.
  int num_planes = 0;
  int p_begin = 0;
  if (a.num_planes > 0) {
    num_planes = a.num_planes;
    p_begin = 0;
  } else {
    const int last = t_idx + a.past_frames;
    p_begin = max(0, last - a.temporal_window + 1);
    num_planes = last + 1 - p_begin;
  }

  for (int pi = 0; pi < num_planes; ++pi) {
    const __hip_bfloat16* k_plane = nullptr;
    const __hip_bfloat16* v_plane = nullptr;
    int raw_wh = 0, raw_ww = 0;
    if (a.num_planes > 0) {
      const Plane& pl = a.planes[pi];
      k_plane = pl.k;
      v_plane = pl.v;
      raw_wh = pl.win_h;
      raw_ww = pl.win_w;
    } else {
      const int p = p_begin + pi;
      raw_wh = a.win_h;
      raw_ww = a.win_w;
      if (p < a.past_frames) {
        k_plane = a.k_past + std::size_t(p) * plane_elems;
        v_plane = a.v_past + std::size_t(p) * plane_elems;
      } else {
        const int rel = p - a.past_frames;
        k_plane = a.k + std::size_t(rel) * plane_elems;
        v_plane = a.v + std::size_t(rel) * plane_elems;
      }
    }

    // Union key bounding box over the valid queries of this 8x8 block.
    int y_min = H, y_max = 0, x_min = W, x_max = 0;
    bool any = false;
    for (int dy = 0; dy < kTileQ; ++dy) {
      const int qy = tile_y + dy;
      if (qy >= H) continue;
      for (int dx = 0; dx < kTileQ; ++dx) {
        const int qx = tile_x + dx;
        if (qx >= W) continue;
        const Box b = query_box(qy, qx, H, W, raw_wh, raw_ww, a.clamp);
        if (b.lo_y >= b.hi_y || b.lo_x >= b.hi_x) continue;
        any = true;
        y_min = min(y_min, b.lo_y);
        y_max = max(y_max, b.hi_y);
        x_min = min(x_min, b.lo_x);
        x_max = max(x_max, b.hi_x);
      }
    }
    if (!any) continue;

    // Per-lane per-row boxes for this warp's 16 rows (rows are 2*i + half).
    int row_lo_y[8], row_hi_y[8], row_lo_x[8], row_hi_x[8];
    bool row_valid[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = 2 * i + half;
      const int dy = r >> 2, dx = r & 3;
      const int qy = wy0 + dy, qx = wx0 + dx;
      if (qy < H && qx < W) {
        const Box b = query_box(qy, qx, H, W, raw_wh, raw_ww, a.clamp);
        row_lo_y[i] = b.lo_y; row_hi_y[i] = b.hi_y;
        row_lo_x[i] = b.lo_x; row_hi_x[i] = b.hi_x;
        row_valid[i] = b.lo_y < b.hi_y && b.lo_x < b.hi_x;
      } else {
        row_lo_y[i] = row_hi_y[i] = row_lo_x[i] = row_hi_x[i] = 0;
        row_valid[i] = false;
      }
    }

    const int box_w = x_max - x_min;
    const int box_keys = (y_max - y_min) * box_w;
    constexpr int kKVecs = kTileK * kVecsPerRow;
    for (int k0 = 0; k0 < box_keys; k0 += kTileK) {
      // Cooperative K/V tile load by all block threads.
      for (int v = tid; v < kKVecs; v += kThreads) {
        const int r = v / kVecsPerRow;
        const int chunk = v - r * kVecsPerRow;
        const int idx = k0 + r;
        uint4 kd = make_uint4(0u, 0u, 0u, 0u), vd = make_uint4(0u, 0u, 0u, 0u);
        if (idx < box_keys) {
          const int dy = idx / box_w;
          const int dx = idx - dy * box_w;
          const int ky = y_min + dy, kx = x_min + dx;
          const std::size_t off = (std::size_t(ky) * W + kx) * kv_row_stride + std::size_t(kv_head) * D + chunk * 8;
          kd = *reinterpret_cast<const uint4*>(k_plane + off);
          vd = *reinterpret_cast<const uint4*>(v_plane + off);
        }
        *reinterpret_cast<uint4*>(&sm.k[r][chunk * 8]) = kd;
        *reinterpret_cast<uint4*>(&sm.v[r][chunk * 8]) = vd;
      }
      __syncthreads();

      // Scores for this 16-key tile: S = Q * K^T.
      fragment<accumulator, 16, 16, 16, float> s;
      fill_fragment(s, 0.0f);
#pragma unroll
      for (int kk = 0; kk < kKIter; ++kk) {
        fragment<matrix_b, 16, 16, 16, hip_bfloat16, col_major> kb;
        load_matrix_sync(kb, reinterpret_cast<const hip_bfloat16*>(&sm.k[0][kk * 16]), D);
        mma_sync(s, qf[kk], kb, s);
      }

      const int key_idx = k0 + col;
      const bool key_valid = key_idx < box_keys;
      int ky = 0, kx = 0;
      if (key_valid) {
        const int dy = key_idx / box_w;
        const int dx = key_idx - dy * box_w;
        ky = y_min + dy;
        kx = x_min + dx;
      }

      float alpha[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const bool in_box = key_valid && row_valid[i] && ky >= row_lo_y[i] && ky < row_hi_y[i] &&
                            kx >= row_lo_x[i] && kx < row_hi_x[i];
        float val = in_box ? s[i] * scale : -INFINITY;
        float rmax = warp_max16(val);
        const float new_m = fmaxf(m[i], rmax);
        const float a = (m[i] > -INFINITY && new_m > -INFINITY) ? expf(m[i] - new_m) : 0.0f;
        const float p = (val > -INFINITY && new_m > -INFINITY) ? expf(val - new_m) : 0.0f;
        const float psum = warp_sum16(p);
        l[i] = l[i] * a + psum;
        m[i] = new_m;
        alpha[i] = a;
        const int row = 2 * i + half;
        sm.p[warp][row][col] = hip_bfloat16(p);
      }
#pragma unroll
      for (int n = 0; n < kOTiles; ++n) {
#pragma unroll
        for (int i = 0; i < 8; ++i) o[n][i] *= alpha[i];
      }
      __syncwarp();

      fragment<matrix_a, 16, 16, 16, hip_bfloat16, row_major> pf;
      load_matrix_sync(pf, reinterpret_cast<const hip_bfloat16*>(&sm.p[warp][0][0]), kTileK);
#pragma unroll
      for (int n = 0; n < kOTiles; ++n) {
        fragment<matrix_b, 16, 16, 16, hip_bfloat16, row_major> vb;
        load_matrix_sync(vb, reinterpret_cast<const hip_bfloat16*>(&sm.v[0][n * 16]), D);
        mma_sync(o[n], pf, vb, o[n]);
      }
      __syncwarp();
      __syncthreads();
    }
  }

  // Write this warp's valid query outputs.
  __hip_bfloat16* out_plane = a.out + std::size_t(t_idx) * q_plane_elems;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r = 2 * i + half;
    const int dy = r >> 2, dx = r & 3;
    const int qy = wy0 + dy, qx = wx0 + dx;
    if (qy >= H || qx >= W) continue;
    const float inv = l[i] > 0.0f ? (1.0f / l[i]) : 0.0f;
    __hip_bfloat16* dst = out_plane + (std::size_t(qy) * W + qx) * q_row_stride +
                          std::size_t(q_head) * D + col;
#pragma unroll
    for (int n = 0; n < kOTiles; ++n) {
      dst[n * 16] = __float2bfloat16_rn(o[n][i] * inv);
    }
  }
}

template <int D>
void launch(Args& a, hipStream_t stream) {
  if (a.scale <= 0.0f) a.scale = 1.0f / std::sqrt(float(D));
  const dim3 grid(static_cast<unsigned>((a.width + kTileQ - 1) / kTileQ),
                  static_cast<unsigned>((a.height + kTileQ - 1) / kTileQ),
                  static_cast<unsigned>(a.t_q * a.q_heads));
  window2d_kernel<D><<<grid, kThreads, 0, stream>>>(a, a.scale);
  CUDA_CHECK(hipGetLastError());
}

}  // namespace

void attend(const Args& args, hipStream_t stream) {
  TELA_CHECK(args.q != nullptr && args.out != nullptr, "window2d::attend: null q or out pointer");
  TELA_CHECK(args.t_q > 0 && args.height > 0 && args.width > 0, "window2d::attend: non-positive t_q/height/width");
  TELA_CHECK(args.height <= 32767 && args.width <= 32767, "window2d::attend: spatial dims exceed 32767");
  TELA_CHECK(args.q_heads > 0 && args.kv_heads > 0 && (args.q_heads % args.kv_heads) == 0,
             "window2d::attend: invalid q_heads/kv_heads");
  TELA_CHECK(args.head_dim == 64 || args.head_dim == 128,
             "window2d::attend: unsupported head_dim " + std::to_string(args.head_dim));
  TELA_CHECK(kernels::is_aligned16(args.q) && kernels::is_aligned16(args.out),
             "window2d::attend: q and out must be 16-byte aligned");

  Args norm = args;
  if (norm.num_planes > 0) {
    TELA_CHECK(norm.t_q == 1 && norm.num_planes <= k_max_planes,
               "window2d::attend: explicit plane mode requires t_q == 1 and num_planes <= k_max_planes");
    for (int i = 0; i < norm.num_planes; ++i) {
      TELA_CHECK(norm.planes[i].k != nullptr && norm.planes[i].v != nullptr,
                 "window2d::attend: null plane k/v");
      TELA_CHECK(kernels::is_aligned16(norm.planes[i].k) && kernels::is_aligned16(norm.planes[i].v),
                 "window2d::attend: plane k/v must be 16-byte aligned");
      TELA_CHECK(norm.planes[i].win_h > 0 && norm.planes[i].win_w > 0,
                 "window2d::attend: non-positive plane window");
    }
  } else {
    TELA_CHECK(norm.k != nullptr && norm.v != nullptr, "window2d::attend: null k or v");
    TELA_CHECK(kernels::is_aligned16(norm.k) && kernels::is_aligned16(norm.v),
               "window2d::attend: k and v must be 16-byte aligned");
    TELA_CHECK(norm.past_frames >= 0, "window2d::attend: negative past_frames");
    if (norm.past_frames > 0) {
      TELA_CHECK(norm.k_past != nullptr && norm.v_past != nullptr,
                 "window2d::attend: null k_past/v_past");
      TELA_CHECK(kernels::is_aligned16(norm.k_past) && kernels::is_aligned16(norm.v_past),
                 "window2d::attend: k_past/v_past must be 16-byte aligned");
    }
    TELA_CHECK(norm.win_h > 0 && norm.win_w > 0, "window2d::attend: non-positive window");
    if (norm.temporal_window <= 0) norm.temporal_window = norm.past_frames + norm.t_q;
  }

  if (norm.head_dim == 64) launch<64>(norm, stream);
  else launch<128>(norm, stream);
}

}  // namespace tela::attn::window2d
