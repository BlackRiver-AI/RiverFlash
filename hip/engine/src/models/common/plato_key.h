#include "hip/hip_runtime.h"
#pragma once

#include "core/arena.h"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime_api.h>

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace tela {

struct PlatoAffine {
  std::vector<float> weight;
  std::vector<float> mu_x;
  std::vector<float> mu_y;
};

class PlatoKey {
 public:
  PlatoKey() = default;
  ~PlatoKey() noexcept;
  PlatoKey(const PlatoKey&) = delete;
  PlatoKey& operator=(const PlatoKey&) = delete;
  PlatoKey(PlatoKey&& other) noexcept;
  PlatoKey& operator=(PlatoKey&& other) noexcept;

  static PlatoKey load(const std::filesystem::path& path, int expected_source_hidden = 0,
                       int expected_target_hidden = 0);

  int source_hidden() const noexcept { return d_source_; }
  int target_hidden() const noexcept { return d_target_; }
  float contrast() const noexcept { return contrast_; }
  bool has_vision() const noexcept { return !vision_.weight.empty(); }
  bool has_token0_sink() const noexcept { return !token0_sink_.empty(); }
  bool empty() const noexcept { return text_.weight.empty(); }

  std::vector<__hip_bfloat16> project(std::span<const __hip_bfloat16> states, std::span<const std::uint8_t> tags,
                                     hipStream_t stream, bool apply_token0_sink = true) const;
  /** Float32-state projection returning float32 output (no token0 sink injection). */
  std::vector<float> project_f32(std::span<const float> states, std::span<const std::uint8_t> tags) const;

  void release_gpu() const noexcept;

 private:
  void ensure_gpu_weights(int device, hipStream_t stream) const;
  void project_rows(const PlatoAffine& affine, const float* d_weight, std::span<const __hip_bfloat16> states,
                    std::span<const int> row_indices, __hip_bfloat16* out, hipStream_t stream) const;
  void project_rows_f32(const PlatoAffine& affine, std::span<const float> states,
                        std::span<const int> row_indices, float* out) const;

  int d_source_ = 0;
  int d_target_ = 0;
  float contrast_ = 1.0f;
  PlatoAffine text_;
  PlatoAffine vision_;
  std::vector<__hip_bfloat16> token0_sink_;

  mutable int device_ = -1;
  mutable Arena weight_arena_;
  mutable Arena work_arena_;
  mutable const float* d_text_weight_ = nullptr;
  mutable const float* d_vision_weight_ = nullptr;
};

}
