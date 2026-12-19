#include "hip/hip_runtime.h"
#pragma once

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>

namespace tela::attn {

inline constexpr int tile = 64;

enum class Path : std::uint8_t {
  mma_int8_f16,
  mma_fp8,
  mma_int8,
  mma_fp4,
};
inline constexpr std::pair<std::string_view, Path> path_names[] = {
    {"mma_int8_f16", Path::mma_int8_f16},
    {"mma_fp8", Path::mma_fp8},
    {"mma_int8", Path::mma_int8},
    {"mma_fp4", Path::mma_fp4}};

enum class Keys : std::uint8_t {
  all,
  routed,
  listed,
  v8_tau,
  v8_topk,
  v8_dense,
};

enum class Reuse : std::uint8_t {
  none,
  store,
  load,
};

struct Rows {
  int active_rows = 0;
  Reuse reuse = Reuse::none;
};

struct Plan {
  Keys keys = Keys::all;
  const std::int32_t* order = nullptr;
  const std::int32_t* inverse = nullptr;
  int sparse_rows = 0;
  float topk = 0, tau = 0;
  const std::int32_t* query_permutation = nullptr;
  const std::int32_t* key_permutation = nullptr;
  std::int32_t* tile_offsets = nullptr;
  std::int32_t* tile_keys = nullptr;
  Rows rows;
  int v8_sink_kv0 = 0, v8_sink_kv1 = 0;
  int v8_sink_q0 = 0, v8_sink_q1 = 0;
  int v8_topk_count = 0;
};

struct Device {
  int sms = 0;
  std::size_t smem_per_sm = 0;
  std::size_t l2 = 0;
};

struct Args {
  const __hip_bfloat16* qkv = nullptr;
  const __hip_bfloat16* q_norm = nullptr;
  const __hip_bfloat16* k_norm = nullptr;
  const __hip_bfloat16* rope = nullptr;
  float eps = 0;
  int rows = 0, heads = 0;
  Device device;
  Path path;
  void* workspace = nullptr;
  std::size_t workspace_bytes = 0;
  __hip_bfloat16* out = nullptr;
  const __hip_bfloat16* q = nullptr;
  const __hip_bfloat16* k = nullptr;
  const __hip_bfloat16* v = nullptr;
  long long q_row_stride = 0, kv_row_stride = 0;
  int kv_rows = 0;
  // V8 ComfyUI layout boundaries (logical row indices; -1 when unknown).
  int v8_video_begin = -1;
  int v8_audio_start = -1;
  bool v8_has_audio = false;
};

std::size_t workspace_bytes(Path path, int rows, int heads, int kv_rows = 0);
std::size_t v8_workspace_bytes(int rows, int heads);
std::size_t v8_dense_workspace_bytes(int rows, int heads);

void attend(const Args& args, const Plan& plan, hipStream_t stream);

}
