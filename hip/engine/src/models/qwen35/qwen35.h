#include "hip/hip_runtime.h"
#pragma once

#include "core/safetensors.h"
#include "models/common/tokenizer.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tela::qwen35 {

struct Config {
  int hidden = 5120;
  int layers = 64;
  int q_heads = 24;
  int kv_heads = 4;
  int head_dim = 256;
  int ffn = 17408;
  int vocab = 248320;
  float rms_eps = 1e-6f;
  float rope_theta = 1e7f;
  int rotary_dim = 64;
  std::array<int, 3> mrope_section = {11, 11, 10};

  int gdn_key_heads = 16;
  int gdn_value_heads = 48;
  int gdn_head_dim = 128;
  int conv_kernel = 4;

  int vis_hidden = 1152;
  int vis_heads = 16;
  int vis_head_dim = 72;
  int vis_ffn = 4304;
  int vis_blocks = 27;
  int patch_size = 16;
  int temporal_patch = 2;
  int spatial_merge = 2;
  int pos_grid = 48;

  int target_hidden = 5120;
  std::vector<int> donor_raw = {0, -2, -10, -20, -32};
  std::vector<int> donor_resolved;  // resolved indices into the (layers+1)-state snapshot stack

  int key_dim() const noexcept { return gdn_key_heads * gdn_head_dim; }
  int value_dim() const noexcept { return gdn_value_heads * gdn_head_dim; }
  int conv_dim() const noexcept { return 2 * key_dim() + value_dim(); }
  int plato_source_hidden() const noexcept { return int(donor_raw.size()) * hidden; }
  bool is_full_attention(int layer) const noexcept { return ((layer + 1) % 4) == 0; }
};

struct Image {
  const std::uint8_t* rgb = nullptr;
  int height = 0;
  int width = 0;
  int label_index = 0;
};

struct PromptInput {
  std::vector<Image> images;
  std::string prompt;
  std::string picture_label = "<Picture %d>: ";
  // Optional pre-tokenized/forced donor override is intentionally not exposed.
};

struct PromptOutput {
  std::vector<__hip_bfloat16> states;
  std::vector<std::uint8_t> tags;
  std::vector<std::int32_t> token_ids;  // final text rows (for diagnostics)
  std::vector<std::int32_t> image_sizes;
  std::vector<std::int32_t> image_indices;
  int template_rows = 0;
};

struct OpenOptions {
  std::filesystem::path tokenizer_dir;        // qwen35 donor tokenizer directory
  std::filesystem::path target_tokenizer_dir; // qwen25 target tokenizer directory (optional; found next to assets)
  std::filesystem::path plato_key;
  std::filesystem::path token0_sink;
  int target_hidden = 5120;
  bool load_vision = true;
  std::size_t vram_budget_bytes = 0;
};

bool is_qwen35_checkpoint(const Safetensors& checkpoint);

class Encoder {
 public:
  static std::unique_ptr<Encoder> load(const std::filesystem::path& checkpoint, const OpenOptions& opts);
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  const Config& config() const noexcept;
  const text_encoder::Tokenizer& tokenizer() const noexcept;

  void set_vram_budget(std::size_t bytes) noexcept;
  void release_gpu() noexcept;
  void release_scratch();

  std::size_t host_bytes() const noexcept;
  std::size_t device_bytes() const noexcept;

  PromptOutput encode_prompt(const PromptInput& input, hipStream_t stream);

  // Minimal token-id encode path (text only), matching Comfy Qwen35 forced segmentation or raw donor encoding.
  std::vector<__hip_bfloat16> encode_ids(std::span<const std::int32_t> ids, std::span<const Image> images,
                                         std::span<const std::pair<int, int>> image_spans, hipStream_t stream);

 private:
  struct Impl;
  explicit Encoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

std::size_t estimate_host_bytes(const Safetensors& checkpoint);

}  // namespace tela::qwen35
