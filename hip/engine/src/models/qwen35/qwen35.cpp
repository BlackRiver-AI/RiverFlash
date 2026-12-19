#include "hip/hip_runtime.h"
#include "models/qwen35/qwen35.h"

#include "core/check.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "kernels/flash/flash.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/linear.h"
#include "models/common/plato_key.h"
#include "models/qwen3vl/kernels/ops.h"
#include "models/qwen3vl/tokens.h"
#include "models/qwen35/kernels/ops.h"

#include <nlohmann/json.hpp>

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <format>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tela::qwen35 {
namespace {

namespace fs = std::filesystem;

constexpr int kHidden = 5120;
constexpr int kLayers = 64;
constexpr int kFfn = 17408;
constexpr int kQHeads = 24;
constexpr int kKvHeads = 4;
constexpr int kHeadDim = 256;
constexpr int kRotaryDim = 64;
constexpr int kKeyDim = 2048;
constexpr int kValueDim = 6144;
constexpr int kConvDim = 10240;
constexpr int kGdnHeads = 48;
constexpr int kGdnHeadDim = 128;
constexpr int kVisHidden = 1152;
constexpr int kVisHeads = 16;
constexpr int kVisHeadDim = 72;
constexpr int kVisFfn = 4304;
constexpr int kVisBlocks = 27;
constexpr int kPatch = 16;
constexpr int kTemporalPatch = 2;
constexpr int kSpatialMerge = 2;
constexpr int kPosGrid = 48;

float bf16_to_f32_bits(const __hip_bfloat16& v) noexcept {
  const std::uint16_t bits = static_cast<__hip_bfloat16_raw>(v).x;
  const std::uint32_t u = std::uint32_t(bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

__hip_bfloat16 f32_to_bf16_bits(float f) noexcept {
  std::uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7fffffffu) <= 0x7f800000u) u += 0x7fffu + ((u >> 16) & 1u);
  __hip_bfloat16_raw raw{};
  raw.x = static_cast<std::uint16_t>(u >> 16);
  return __hip_bfloat16(raw);
}

// Comfy RMSNorm with add=True computes weight + 1.0 in the model dtype (BF16), then casts to FP32.
std::vector<float> rms_scale_plus_one(const Safetensors& st, std::string_view name, int n) {
  const TensorView& tv = expect_tensor(st, name, Dtype::bf16, {n});
  const auto* src = reinterpret_cast<const __hip_bfloat16*>(tv.data);
  std::vector<float> out(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    const float w = bf16_to_f32_bits(src[i]);
    out[static_cast<std::size_t>(i)] = bf16_to_f32_bits(f32_to_bf16_bits(w + 1.0f));
  }
  return out;
}

std::vector<float> direct_bf16_f32(const Safetensors& st, std::string_view name, int n) {
  const TensorView& tv = expect_tensor(st, name, Dtype::bf16, {n});
  const auto* src = reinterpret_cast<const __hip_bfloat16*>(tv.data);
  std::vector<float> out(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) out[static_cast<std::size_t>(i)] = bf16_to_f32_bits(src[i]);
  return out;
}

std::vector<float> conv_weight_f32(const Safetensors& st, std::string_view name, int channels, int k) {
  const TensorView& tv = expect_tensor(st, name, Dtype::bf16, {channels, 1, k});
  const auto* src = reinterpret_cast<const __hip_bfloat16*>(tv.data);
  std::vector<float> out(static_cast<std::size_t>(channels) * static_cast<std::size_t>(k));
  for (std::size_t i = 0; i < out.size(); ++i) out[i] = bf16_to_f32_bits(src[i]);
  return out;
}

float e4m3_to_float(std::uint8_t b) noexcept {
  const int sign = b >> 7;
  const int exp = (b >> 3) & 0xF;
  const int mant = b & 0x7;
  if (exp == 15 && mant == 7) return 0.0f;
  const float v = (exp == 0) ? std::ldexp(float(mant), -9) : std::ldexp(1.0f + float(mant) / 8.0f, exp - 7);
  return sign ? -v : v;
}

struct LinearHost {
  int rows = 0, cols = 0;
  std::vector<std::int8_t> codes;  // [rows, cols]
  std::vector<float> scale;        // [rows] = s_channel
  bool empty() const noexcept { return codes.empty(); }
};

// Decode exact Comfy W4A8 layout: packed nibbles [N, K/2] (even low nibble), group-16 E4M3
// relative scales and codebook -> int8 rotated codes, plus FP32 per-channel scale.
void decode_w4a8(const Safetensors& st, std::string_view base, int rows, int cols, LinearHost& out) {
  const int groups = cols / 16;
  const TensorView& packed = expect_tensor(st, std::string(base) + ".weight", Dtype::i8, {rows, cols / 2});
  const TensorView& srel = expect_tensor(st, std::string(base) + ".weight_s_rel", Dtype::f8_e4m3, {rows, groups});
  const TensorView& sch = expect_tensor(st, std::string(base) + ".weight_s_channel", Dtype::f32, {rows});
  const TensorView& cb = expect_tensor(st, std::string(base) + ".weight_codebook", Dtype::f32, {16});
  std::array<float, 16> codebook{};
  std::memcpy(codebook.data(), cb.data, sizeof(float) * 16);
  const auto* channel = reinterpret_cast<const float*>(sch.data);
  const auto* srel_bytes = reinterpret_cast<const std::uint8_t*>(srel.data);
  const auto* wbytes = reinterpret_cast<const std::int8_t*>(packed.data);

  out.rows = rows;
  out.cols = cols;
  out.codes.resize(std::size_t(rows) * cols);
  out.scale.resize(std::size_t(rows));
  std::memcpy(out.scale.data(), channel, sizeof(float) * std::size_t(rows));

  const int thread_count = std::max(1, std::min<int>(int(std::thread::hardware_concurrency()), 32));
  auto work = [&](int tid) {
    const int row_begin = rows * tid / thread_count;
    const int row_end = rows * (tid + 1) / thread_count;
    for (int r = row_begin; r < row_end; ++r) {
      const std::uint8_t* rel = srel_bytes + std::size_t(r) * groups;
      const std::int8_t* src = wbytes + std::size_t(r) * (cols / 2);
      std::int8_t* dst = out.codes.data() + std::size_t(r) * cols;
      for (int g = 0; g < groups; ++g) {
        const float s = e4m3_to_float(rel[g]);
        const std::uint8_t* p = reinterpret_cast<const std::uint8_t*>(src + g * 8);
        std::int8_t* d = dst + g * 16;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float v0 = codebook[p[j] & 0xF] * s;
          const float v1 = codebook[(p[j] >> 4) & 0xF] * s;
          const int q0 = int(std::nearbyint(v0));
          const int q1 = int(std::nearbyint(v1));
          d[2 * j] = static_cast<std::int8_t>(std::clamp(q0, -127, 127));
          d[2 * j + 1] = static_cast<std::int8_t>(std::clamp(q1, -127, 127));
        }
      }
    }
  };
  std::vector<std::thread> threads;
  threads.reserve(std::size_t(thread_count - 1));
  for (int t = 1; t < thread_count; ++t) threads.emplace_back(work, t);
  work(0);
  for (auto& th : threads) th.join();
}

struct LoraPair {
  int rank = 0, in_cols = 0, out_cols = 0;
  float scale = 1.0f;
  std::vector<float> a;  // [rank, in_cols]
  std::vector<float> b;  // [out_cols, rank]
  bool empty() const noexcept { return a.empty() || b.empty(); }
};

struct LayerLora {
  LoraPair q, k, v, o;
  LoraPair gate, up, down;
};

struct LayerHost {
  bool is_attn = false;
  LinearHost in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj;
  std::vector<float> conv_w;  // [conv_dim, 4]
  std::vector<float> a_log;
  std::vector<float> dt_bias;
  std::vector<float> gdn_norm;
  LinearHost q_proj, k_proj, v_proj, o_proj;
  std::vector<float> q_norm, k_norm;
  LinearHost gate_proj, up_proj, down_proj;
  std::vector<float> ln1, ln2;
  LayerLora lora;
};

struct DevLora {
  const float* a = nullptr;
  const float* b = nullptr;
  int rank = 0, in_cols = 0, out_cols = 0;
  float scale = 1.0f;
  bool empty() const noexcept { return a == nullptr || b == nullptr; }
};

struct DevLayerLora {
  DevLora q, k, v, o, gate, up, down;
};

struct LayerNormPtrs {
  const float* ln1 = nullptr;
  const float* ln2 = nullptr;
  const float* qnorm = nullptr;
  const float* knorm = nullptr;
  const float* conv = nullptr;
  const float* a_log = nullptr;
  const float* dt_bias = nullptr;
  const float* gdn_norm = nullptr;
};

struct DevVisionBlock {
  const float* qkv_w = nullptr;
  const float* qkv_b = nullptr;
  const float* proj_w = nullptr;
  const float* proj_b = nullptr;
  const float* fc1_w = nullptr;
  const float* fc1_b = nullptr;
  const float* fc2_w = nullptr;
  const float* fc2_b = nullptr;
  const float* norm1_w = nullptr;
  const float* norm1_b = nullptr;
  const float* norm2_w = nullptr;
  const float* norm2_b = nullptr;
  DevLora qkv{}, proj{}, fc1{}, fc2{};
};

struct DevVision {
  const float* patch_w = nullptr;
  const float* patch_b = nullptr;
  const __hip_bfloat16* pos = nullptr;
  std::vector<DevVisionBlock> blocks;
  const float* merger_norm_w = nullptr;
  const float* merger_norm_b = nullptr;
  const float* merger_fc1_w = nullptr;
  const float* merger_fc1_b = nullptr;
  const float* merger_fc2_w = nullptr;
  const float* merger_fc2_b = nullptr;
  DevLora merger_fc1{}, merger_fc2{};
};

template <class T>
struct DevBuf {
  T* ptr = nullptr;
  std::size_t count = 0;
  DevBuf() = default;
  explicit DevBuf(std::size_t n) { alloc(n); }
  ~DevBuf() { release(); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), count(o.count) { o.ptr = nullptr; o.count = 0; }
  DevBuf& operator=(DevBuf&& o) noexcept {
    if (this != &o) {
      release();
      ptr = o.ptr; count = o.count;
      o.ptr = nullptr; o.count = 0;
    }
    return *this;
  }
  void alloc(std::size_t n) {
    release();
    if (n) {
      CUDA_CHECK(hipMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)));
      count = n;
    }
  }
  void release() noexcept {
    if (ptr) CUDA_CHECK(hipFree(ptr));
    ptr = nullptr;
    count = 0;
  }
};

void check_hip(hipError_t e, const char* what) {
  if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}
void memcpy_h2d(void* dst, const void* src, std::size_t bytes, hipStream_t stream) {
  if (bytes == 0) return;
  check_hip(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream), "qwen35 h2d");
}
void memcpy_d2h(void* dst, const void* src, std::size_t bytes, hipStream_t stream) {
  if (bytes == 0) return;
  check_hip(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, stream), "qwen35 d2h");
  check_hip(hipStreamSynchronize(stream), "qwen35 d2h sync");
}
void sync_stream(hipStream_t stream) { check_hip(hipStreamSynchronize(stream), "qwen35 stream sync"); }

std::vector<int> parse_int_list(std::string_view text) {
  std::vector<int> out;
  const char* p = text.data();
  const char* e = p + text.size();
  while (p < e) {
    while (p < e && (*p == ' ' || *p == '[' || *p == ']' || *p == ',' || *p == '\t')) ++p;
    if (p >= e) break;
    char* stop = nullptr;
    const long v = std::strtol(p, &stop, 10);
    if (stop == p) break;
    out.push_back(int(v));
    p = stop;
  }
  return out;
}

fs::path find_asset_dir(std::string_view name, const fs::path& near = {}) {
  std::vector<fs::path> cands;
  if (!near.empty()) cands.push_back(near.parent_path() / std::string(name));
  if (const fs::path exe = os::executable_dir(); !exe.empty()) {
    for (const char* rel : {"assets/", "../assets/", "../../assets/", "../../../assets/"})
      cands.push_back(exe / (std::string(rel) + std::string(name)));
  }
#ifdef TELA_ASSETS_DIR
  cands.push_back(parse::path_from_utf8(TELA_ASSETS_DIR) / std::string(name));
#endif
  const fs::path comfy = "/home/zardoz/comfyui-vanilla-gfx1151/ComfyUI/comfy/text_encoders";
  cands.push_back(comfy / std::string(name));
  for (const fs::path& c : cands) {
    std::error_code ec;
    if (fs::is_directory(c, ec) && !ec && fs::is_regular_file(c / "vocab.json", ec) && !ec) return c;
  }
  throw std::runtime_error("qwen35: tokenizer directory '" + std::string(name) + "' not found");
}

LoraPair read_lora_pair(const Safetensors& key, const std::string& module, float scale) {
  const std::string pa = "te_lora." + module + ".lora_A";
  const std::string pb = "te_lora." + module + ".lora_B";
  if (!key.has(pa) || !key.has(pb)) return {};
  const TensorView& av = key.at(pa);
  const TensorView& bv = key.at(pb);
  if (av.shape.size() != 2 || bv.shape.size() != 2)
    throw std::runtime_error(key.path().string() + ": invalid LoRA shapes for " + module);
  LoraPair out;
  out.rank = int(av.shape[0]);
  out.in_cols = int(av.shape[1]);
  out.out_cols = int(bv.shape[0]);
  out.scale = scale;
  out.a = read_as<float>(key, pa);
  out.b = read_as<float>(key, pb);
  if (bv.shape[1] != av.shape[0])
    throw std::runtime_error(key.path().string() + ": LoRA rank mismatch for " + module);
  return out;
}

LoraPair read_vis_lora_pair(const Safetensors& key, const std::string& module, float scale) {
  const std::string ma = "vis_lora." + module + ".lora_A";
  const std::string mb = "vis_lora." + module + ".lora_B";
  if (!key.has(ma) || !key.has(mb)) return {};
  const TensorView& av = key.at(ma);
  const TensorView& bv = key.at(mb);
  if (av.shape.size() != 2 || bv.shape.size() != 2)
    throw std::runtime_error(key.path().string() + ": invalid vision LoRA shapes for " + module);
  LoraPair out;
  out.rank = int(av.shape[0]);
  out.in_cols = int(av.shape[1]);
  out.out_cols = int(bv.shape[0]);
  out.scale = scale;
  out.a = read_as<float>(key, ma);
  out.b = read_as<float>(key, mb);
  if (bv.shape[1] != av.shape[0])
    throw std::runtime_error(key.path().string() + ": vision LoRA rank mismatch for " + module);
  return out;
}

}  // namespace

struct Encoder::Impl {
  Config cfg;
  fs::path checkpoint_path;
  fs::path tokenizer_dir;
  fs::path target_tokenizer_dir;
  fs::path plato_path;
  std::optional<Safetensors> ckpt;
  text_encoder::Tokenizer donor_tok;
  text_encoder::Tokenizer target_tok;
  std::optional<PlatoKey> plato;
  std::unique_ptr<Safetensors> key_file;
  float te_lora_scale = 1.0f;
  float vis_lora_scale = 1.0f;
  std::vector<int> donor_resolved;  // one stack index per metadata donor layer (metadata order)
  std::vector<LayerHost> layers;
  const __hip_bfloat16* embed_table = nullptr;
  int vocab = 0;
  std::vector<float> final_norm;
  std::vector<float> token0_sink;
  std::size_t host_weight_bytes = 0;
  std::size_t vram_budget = 0;
  int device = -1;
  bool gpu_ready = false;
  bool load_vision = true;

  // device persistent per-encoder state
  DevBuf<float> d_norm_buf;
  std::vector<LayerNormPtrs> d_norm_ptrs;
  DevBuf<__hip_bfloat16> d_pos;
  DevBuf<float> d_vis_weights;
  DevBuf<__hip_bfloat16> d_vis_tmp;
  DevBuf<float> d_vis_lora;
  DevVision d_vis;

  // per-layer streamed staging
  struct LayerStaging {
    struct Slot {
      std::int8_t* codes = nullptr;
      std::size_t codes_bytes = 0;
      float* scale = nullptr;
      std::size_t scale_count = 0;
      void ensure(int rows, int cols) {
        const std::size_t cb = std::size_t(rows) * std::size_t(cols);
        if (cb > codes_bytes) {
          if (codes) CUDA_CHECK(hipFree(codes));
          CUDA_CHECK(hipMalloc(reinterpret_cast<void**>(&codes), cb));
          codes_bytes = cb;
        }
        const std::size_t sn = std::size_t(rows);
        if (sn > scale_count) {
          if (scale) CUDA_CHECK(hipFree(scale));
          CUDA_CHECK(hipMalloc(reinterpret_cast<void**>(&scale), sn * sizeof(float)));
          scale_count = sn;
        }
      }
      void release() noexcept {
        if (codes) CUDA_CHECK(hipFree(codes));
        if (scale) CUDA_CHECK(hipFree(scale));
        codes = nullptr; scale = nullptr;
        codes_bytes = 0; scale_count = 0;
      }
    };
    Slot qkv, z, a, b, out_proj, q, k, v, o, gate, up, down;
    DevBuf<float> lora;
    std::size_t lora_cap = 0;
    void release() noexcept {
      qkv.release(); z.release(); a.release(); b.release(); out_proj.release();
      q.release(); k.release(); v.release(); o.release(); gate.release(); up.release(); down.release();
      lora.release(); lora_cap = 0;
    }
  } staging;

  Impl(const fs::path& checkpoint, const OpenOptions& opts)
      : checkpoint_path(checkpoint),
        tokenizer_dir(opts.tokenizer_dir.empty() ? find_asset_dir("qwen35-tokenizer") : opts.tokenizer_dir),
        target_tokenizer_dir(opts.target_tokenizer_dir.empty() ? find_asset_dir("qwen25-tokenizer", tokenizer_dir)
                                                               : opts.target_tokenizer_dir),
        plato_path(opts.plato_key),
        donor_tok(tokenizer_dir),
        target_tok(target_tokenizer_dir) {
    cfg.target_hidden = opts.target_hidden > 0 ? opts.target_hidden : kHidden;
    vram_budget = opts.vram_budget_bytes;
    load_vision = opts.load_vision;
    load_model(opts);
  }
  ~Impl() { release_gpu(); }

  void load_model(const OpenOptions& opts);
  void ensure_gpu(hipStream_t stream);
  void release_gpu() noexcept;
  void upload_vision_weights(hipStream_t stream);
  void upload_norm_buffers(hipStream_t stream);
  void upload_layer_weights(const LayerHost& L, LayerStaging& st, hipStream_t stream);
  void upload_layer_lora(const LayerLora& src, DevLayerLora& dst, hipStream_t stream);
  void gemm_f32(const LayerStaging::Slot& slot, const LinearHost& src, const float* x, int rows, float* y,
                std::int8_t* xq_codes, float* xq_scale, hipStream_t stream);
  void add_lora_f32(const DevLora& lora, const float* x, int rows, float* y, int y_cols, float* tmp,
                    hipStream_t stream);
  void vision_gemm(const float* w, const float* bias, const float* x, int rows, int w_rows, int w_cols, float* y,
                   hipStream_t stream);
  std::vector<float> run_vision(std::span<const Image> images, std::vector<int>& merged_counts,
                                std::vector<int>& grids_h, std::vector<int>& grids_w, hipStream_t stream);
  void lm_forward(const std::vector<float>& initial_h, int rows, const std::vector<float>& positions,
                  std::vector<std::vector<float>>& donor_states, hipStream_t stream);
  PromptOutput encode_prompt(const PromptInput& input, hipStream_t stream);
  std::vector<__hip_bfloat16> encode_ids(std::span<const std::int32_t> ids, std::span<const Image> images,
                                         std::span<const std::pair<int, int>> image_spans, hipStream_t stream);
};

void Encoder::Impl::load_model(const OpenOptions& opts) {
  ckpt.emplace(checkpoint_path);
  const Safetensors& st = *ckpt;
  if (!is_qwen35_checkpoint(st))
    throw std::runtime_error(checkpoint_path.string() + ": not a Qwen3.8/Qwen3.5 text encoder checkpoint");

  const TensorView& emb = expect_tensor(st, "model.language_model.embed_tokens.weight", Dtype::bf16, {248320, kHidden});
  embed_table = reinterpret_cast<const __hip_bfloat16*>(emb.data);
  vocab = int(emb.shape[0]);
  cfg.vocab = vocab;
  final_norm = rms_scale_plus_one(st, "model.language_model.norm.weight", kHidden);

  if (!plato_path.empty()) {
    key_file = std::make_unique<Safetensors>(plato_path);
    const auto& meta = key_file->metadata();
    std::string donor_meta = "[0, -2, -10, -20, -32]";
    if (const auto it = meta.find("donor_layers"); it != meta.end()) donor_meta = it->second;
    cfg.donor_raw = parse_int_list(donor_meta);
    if (cfg.donor_raw.empty()) throw std::runtime_error(plato_path.string() + ": donor_layers metadata is empty");
    cfg.donor_resolved.clear();
    for (int raw : cfg.donor_raw) {
      int v = raw >= 0 ? raw : (cfg.layers + 1) + raw;
      if (v < 0 || v > cfg.layers)
        throw std::runtime_error(plato_path.string() + ": donor layer " + std::to_string(raw) +
                                 " outside the " + std::to_string(cfg.layers + 1) + "-state stack");
      cfg.donor_resolved.push_back(v);
    }
    if (const auto it = meta.find("has_te_lora"); it != meta.end() && it->second == "true") {
      const float rank = std::max(1.0f, std::stof(meta.count("lora_rank") ? meta.at("lora_rank") : "32"));
      const float alpha = std::stof(meta.count("lora_alpha") ? meta.at("lora_alpha") : std::to_string(rank));
      te_lora_scale = alpha / rank;
    } else {
      te_lora_scale = 0.0f;
    }
    if (const auto it = meta.find("has_vis_lora"); it != meta.end() && it->second == "true") {
      const float rank = std::max(1.0f, std::stof(meta.count("vis_lora_rank") ? meta.at("vis_lora_rank") : "16"));
      const float alpha = std::stof(meta.count("vis_lora_alpha") ? meta.at("vis_lora_alpha") : std::to_string(rank));
      vis_lora_scale = alpha / rank;
    } else {
      vis_lora_scale = 0.0f;
    }
    plato.emplace(PlatoKey::load(plato_path, int(cfg.donor_raw.size()) * cfg.hidden, cfg.target_hidden));
    donor_resolved = cfg.donor_resolved;
    fs::path sink_path = opts.token0_sink;
    if (sink_path.empty()) {
      const fs::path sibling = plato_path.parent_path() / "h3_qwen32b_token0_sink.safetensors";
      std::error_code ec;
      if (fs::is_regular_file(sibling, ec) && !ec) sink_path = sibling;
    }
    if (!sink_path.empty()) {
      try {
        Safetensors sink_st(sink_path);
        std::string key_name;
        if (sink_st.has("token0_sink")) key_name = "token0_sink";
        else if (!sink_st.names().empty()) key_name = sink_st.names().front();
        if (!key_name.empty()) {
          std::vector<float> vals = read_as<float>(sink_st, key_name);
          if (vals.size() == std::size_t(cfg.target_hidden)) token0_sink = std::move(vals);
        }
      } catch (const std::exception& e) {
        log("qwen35", "token0_sink ignored: " + std::string(e.what()));
      }
    }
  } else {
    cfg.donor_resolved = {cfg.layers};
    donor_resolved = {cfg.layers};
  }

  auto load_linear = [&](const std::string& base, int rows, int cols, LinearHost& dst) {
    decode_w4a8(st, base, rows, cols, dst);
    host_weight_bytes += dst.codes.size() + dst.scale.size() * sizeof(float);
  };

  layers.assign(std::size_t(cfg.layers), {});
  for (int li = 0; li < cfg.layers; ++li) {
    LayerHost& L = layers[std::size_t(li)];
    const std::string p = "model.language_model.layers." + std::to_string(li) + ".";
    L.is_attn = cfg.is_full_attention(li);
    L.ln1 = rms_scale_plus_one(st, p + "input_layernorm.weight", kHidden);
    L.ln2 = rms_scale_plus_one(st, p + "post_attention_layernorm.weight", kHidden);
    host_weight_bytes += std::size_t(2) * kHidden * sizeof(float);
    if (L.is_attn) {
      load_linear(p + "self_attn.q_proj", 2 * kQHeads * kHeadDim, kHidden, L.q_proj);
      load_linear(p + "self_attn.k_proj", kKvHeads * kHeadDim, kHidden, L.k_proj);
      load_linear(p + "self_attn.v_proj", kKvHeads * kHeadDim, kHidden, L.v_proj);
      load_linear(p + "self_attn.o_proj", kHidden, kQHeads * kHeadDim, L.o_proj);
      L.q_norm = rms_scale_plus_one(st, p + "self_attn.q_norm.weight", kHeadDim);
      L.k_norm = rms_scale_plus_one(st, p + "self_attn.k_norm.weight", kHeadDim);
      host_weight_bytes += std::size_t(2) * kHeadDim * sizeof(float);
    } else {
      load_linear(p + "linear_attn.in_proj_qkv", kConvDim, kHidden, L.in_proj_qkv);
      load_linear(p + "linear_attn.in_proj_z", kValueDim, kHidden, L.in_proj_z);
      load_linear(p + "linear_attn.in_proj_a", kGdnHeads, kHidden, L.in_proj_a);
      load_linear(p + "linear_attn.in_proj_b", kGdnHeads, kHidden, L.in_proj_b);
      load_linear(p + "linear_attn.out_proj", kHidden, kValueDim, L.out_proj);
      L.conv_w = conv_weight_f32(st, p + "linear_attn.conv1d.weight", kConvDim, 4);
      L.a_log = direct_bf16_f32(st, p + "linear_attn.A_log", kGdnHeads);
      L.dt_bias = direct_bf16_f32(st, p + "linear_attn.dt_bias", kGdnHeads);
      L.gdn_norm = direct_bf16_f32(st, p + "linear_attn.norm.weight", kGdnHeadDim);
      host_weight_bytes += (L.conv_w.size() + L.a_log.size() + L.dt_bias.size() + L.gdn_norm.size()) * sizeof(float);
    }
    load_linear(p + "mlp.gate_proj", kFfn, kHidden, L.gate_proj);
    load_linear(p + "mlp.up_proj", kFfn, kHidden, L.up_proj);
    load_linear(p + "mlp.down_proj", kHidden, kFfn, L.down_proj);

    if (key_file && te_lora_scale > 0.0f) {
      const std::string lp = "layers." + std::to_string(li) + ".";
      L.lora.gate = read_lora_pair(*key_file, lp + "mlp.gate_proj", te_lora_scale);
      L.lora.up = read_lora_pair(*key_file, lp + "mlp.up_proj", te_lora_scale);
      L.lora.down = read_lora_pair(*key_file, lp + "mlp.down_proj", te_lora_scale);
      if (L.is_attn) {
        L.lora.q = read_lora_pair(*key_file, lp + "self_attn.q_proj", te_lora_scale);
        L.lora.k = read_lora_pair(*key_file, lp + "self_attn.k_proj", te_lora_scale);
        L.lora.v = read_lora_pair(*key_file, lp + "self_attn.v_proj", te_lora_scale);
        L.lora.o = read_lora_pair(*key_file, lp + "self_attn.o_proj", te_lora_scale);
      }
    }
  }
  if (opts.load_vision) {
    expect_tensor(st, "model.visual.patch_embed.proj.weight", Dtype::bf16,
                  {kVisHidden, 3, kTemporalPatch, kPatch, kPatch});
    expect_tensor(st, "model.visual.patch_embed.proj.bias", Dtype::bf16, {kVisHidden});
    expect_tensor(st, "model.visual.pos_embed.weight", Dtype::bf16, {kPosGrid * kPosGrid, kVisHidden});
  }
  log("qwen35", std::format("loaded layers={} donors={} host_gib={:.2f} lora={}", cfg.layers, donor_resolved.size(),
                            double(host_weight_bytes) / double(std::size_t(1) << 30),
                            key_file && te_lora_scale > 0 ? "te+vis" : "none"));
}

namespace {
void widen_bf16_tensor(const TensorView& tv, float* dst, DevBuf<__hip_bfloat16>& tmp, hipStream_t stream) {
  std::size_t count = 1;
  for (std::int64_t d : tv.shape) count *= static_cast<std::size_t>(d);
  if (tv.dtype != Dtype::bf16) throw std::runtime_error("qwen35: expected BF16 tensor");
  if ((count % 4) != 0) throw std::runtime_error("qwen35: BF16 widen tensor size not divisible by 4");
  if (tmp.count < count) {
    tmp.release();
    tmp.alloc(count);
  }
  memcpy_h2d(tmp.ptr, tv.data, count * sizeof(__hip_bfloat16), stream);
  text_encoder::vision_ops::widen_bf16(tmp.ptr, dst, count, stream);
}
}  // namespace

void Encoder::Impl::upload_vision_weights(hipStream_t stream) {
  if (!load_vision || !ckpt) return;
  const Safetensors& st = *ckpt;
  if (!st.has("model.visual.patch_embed.proj.weight")) return;
  const std::string vis = "model.visual.";

  struct Spec { std::string name; std::size_t count; };
  std::vector<Spec> specs;
  std::size_t total = 0;
  auto spec = [&](const std::string& name, std::size_t count) {
    specs.push_back({name, count});
    total += count;
  };
  spec(vis + "patch_embed.proj.weight", std::size_t(kVisHidden) * 3 * kTemporalPatch * kPatch * kPatch);
  spec(vis + "patch_embed.proj.bias", kVisHidden);
  for (int b = 0; b < kVisBlocks; ++b) {
    const std::string bp = vis + "blocks." + std::to_string(b) + ".";
    spec(bp + "attn.qkv.weight", std::size_t(3 * kVisHidden) * kVisHidden);
    spec(bp + "attn.qkv.bias", 3 * kVisHidden);
    spec(bp + "attn.proj.weight", std::size_t(kVisHidden) * kVisHidden);
    spec(bp + "attn.proj.bias", kVisHidden);
    spec(bp + "mlp.linear_fc1.weight", std::size_t(kVisFfn) * kVisHidden);
    spec(bp + "mlp.linear_fc1.bias", kVisFfn);
    spec(bp + "mlp.linear_fc2.weight", std::size_t(kVisHidden) * kVisFfn);
    spec(bp + "mlp.linear_fc2.bias", kVisHidden);
    spec(bp + "norm1.weight", kVisHidden);
    spec(bp + "norm1.bias", kVisHidden);
    spec(bp + "norm2.weight", kVisHidden);
    spec(bp + "norm2.bias", kVisHidden);
  }
  spec(vis + "merger.norm.weight", kVisHidden);
  spec(vis + "merger.norm.bias", kVisHidden);
  spec(vis + "merger.linear_fc1.weight", std::size_t(4 * kVisHidden) * (4 * kVisHidden));
  spec(vis + "merger.linear_fc1.bias", 4 * kVisHidden);
  spec(vis + "merger.linear_fc2.weight", std::size_t(kHidden) * (4 * kVisHidden));
  spec(vis + "merger.linear_fc2.bias", kHidden);

  // pos_embed table stays BF16 on device.
  {
    const TensorView& posv = expect_tensor(st, vis + "pos_embed.weight", Dtype::bf16,
                                           {kPosGrid * kPosGrid, kVisHidden});
    constexpr std::size_t kPosElems = std::size_t(kPosGrid) * kPosGrid * kVisHidden;
    d_pos.alloc(kPosElems);
    memcpy_h2d(d_pos.ptr, posv.data, kPosElems * sizeof(__hip_bfloat16), stream);
  }

  d_vis_weights.alloc(total);
  float* cur = d_vis_weights.ptr;
  std::size_t si = 0;
  auto next = [&]() -> float* {
    const Spec& sp = specs[si++];
    const TensorView& tv = st.at(sp.name);
    std::size_t count = 1;
    for (std::int64_t d : tv.shape) count *= static_cast<std::size_t>(d);
    if (count != sp.count)
      throw std::runtime_error(checkpoint_path.string() + ": shape mismatch on " + sp.name);
    float* dst = cur;
    widen_bf16_tensor(tv, dst, d_vis_tmp, stream);
    cur += sp.count;
    return dst;
  };
  d_vis.patch_w = next();
  d_vis.patch_b = next();
  d_vis.blocks.resize(kVisBlocks);
  for (int b = 0; b < kVisBlocks; ++b) {
    DevVisionBlock& db = d_vis.blocks[std::size_t(b)];
    db.qkv_w = next();
    db.qkv_b = next();
    db.proj_w = next();
    db.proj_b = next();
    db.fc1_w = next();
    db.fc1_b = next();
    db.fc2_w = next();
    db.fc2_b = next();
    db.norm1_w = next();
    db.norm1_b = next();
    db.norm2_w = next();
    db.norm2_b = next();
  }
  d_vis.merger_norm_w = next();
  d_vis.merger_norm_b = next();
  d_vis.merger_fc1_w = next();
  d_vis.merger_fc1_b = next();
  d_vis.merger_fc2_w = next();
  d_vis.merger_fc2_b = next();
  d_vis.pos = d_pos.ptr;
  if (si != specs.size()) throw std::runtime_error("qwen35: internal vision weight spec mismatch");

  if (key_file && vis_lora_scale > 0.0f) {
    struct Pending { DevLora* dst; LoraPair pair; std::size_t a_off, b_off; };
    std::vector<Pending> pending;
    std::vector<float> host;
    auto collect = [&](const std::string& module, DevLora& dst) {
      LoraPair p = read_vis_lora_pair(*key_file, module, vis_lora_scale);
      if (p.empty()) return;
      const std::size_t a_off = host.size();
      host.insert(host.end(), p.a.begin(), p.a.end());
      const std::size_t b_off = host.size();
      host.insert(host.end(), p.b.begin(), p.b.end());
      pending.push_back({&dst, std::move(p), a_off, b_off});
    };
    for (int b = 0; b < kVisBlocks; ++b) {
      const std::string bp = "visual.blocks." + std::to_string(b) + ".";
      DevVisionBlock& db = d_vis.blocks[std::size_t(b)];
      collect(bp + "attn.qkv", db.qkv);
      collect(bp + "attn.proj", db.proj);
      collect(bp + "mlp.linear_fc1", db.fc1);
      collect(bp + "mlp.linear_fc2", db.fc2);
    }
    collect("visual.merger.linear_fc1", d_vis.merger_fc1);
    collect("visual.merger.linear_fc2", d_vis.merger_fc2);
    if (!host.empty()) {
      d_vis_lora.alloc(host.size());
      memcpy_h2d(d_vis_lora.ptr, host.data(), host.size() * sizeof(float), stream);
      for (Pending& e : pending) {
        e.dst->a = d_vis_lora.ptr + e.a_off;
        e.dst->b = d_vis_lora.ptr + e.b_off;
        e.dst->rank = e.pair.rank;
        e.dst->in_cols = e.pair.in_cols;
        e.dst->out_cols = e.pair.out_cols;
        e.dst->scale = e.pair.scale;
      }
    }
  }
}

void Encoder::Impl::upload_norm_buffers(hipStream_t stream) {
  std::size_t total = 0;
  for (const LayerHost& L : layers) {
    total += 2 * kHidden;
    if (L.is_attn) total += 2 * kHeadDim;
    else total += std::size_t(kConvDim) * 4 + 2 * kGdnHeads + kGdnHeadDim;
  }
  d_norm_buf.alloc(total);
  d_norm_ptrs.assign(layers.size(), {});
  float* cur = d_norm_buf.ptr;
  auto put = [&](const std::vector<float>& v) -> const float* {
    if (v.empty()) return nullptr;
    float* dst = cur;
    memcpy_h2d(dst, v.data(), v.size() * sizeof(float), stream);
    cur += v.size();
    return dst;
  };
  for (std::size_t li = 0; li < layers.size(); ++li) {
    const LayerHost& L = layers[li];
    LayerNormPtrs& P = d_norm_ptrs[li];
    P.ln1 = put(L.ln1);
    P.ln2 = put(L.ln2);
    if (L.is_attn) {
      P.qnorm = put(L.q_norm);
      P.knorm = put(L.k_norm);
    } else {
      P.conv = put(L.conv_w);
      P.a_log = put(L.a_log);
      P.dt_bias = put(L.dt_bias);
      P.gdn_norm = put(L.gdn_norm);
    }
  }
  staging.qkv.ensure(kConvDim, kHidden);
  staging.z.ensure(kValueDim, kHidden);
  staging.a.ensure(kGdnHeads, kHidden);
  staging.b.ensure(kGdnHeads, kHidden);
  staging.out_proj.ensure(kHidden, kValueDim);
  staging.q.ensure(2 * kQHeads * kHeadDim, kHidden);
  staging.k.ensure(kKvHeads * kHeadDim, kHidden);
  staging.v.ensure(kKvHeads * kHeadDim, kHidden);
  staging.o.ensure(kHidden, kQHeads * kHeadDim);
  staging.gate.ensure(kFfn, kHidden);
  staging.up.ensure(kFfn, kHidden);
  staging.down.ensure(kHidden, kFfn);
}

void Encoder::Impl::ensure_gpu(hipStream_t stream) {
  int dev = 0;
  check_hip(hipGetDevice(&dev), "qwen35 hipGetDevice");
  if (gpu_ready && device == dev) return;
  release_gpu();
  device = dev;
  upload_norm_buffers(stream);
  upload_vision_weights(stream);
  sync_stream(stream);
  gpu_ready = true;
}

void Encoder::Impl::release_gpu() noexcept {
  if (!gpu_ready && device < 0) return;
  if (device >= 0) {
    int prev = -1;
    const bool switched = (hipGetDevice(&prev) == hipSuccess && prev != device && hipSetDevice(device) == hipSuccess);
    staging.release();
    d_norm_buf.release();
    d_pos.release();
    d_vis_weights.release();
    d_vis_tmp.release();
    d_vis_lora.release();
    d_vis.blocks.clear();
    d_vis = {};
    d_norm_ptrs.clear();
    if (switched) (void)hipSetDevice(prev);
  }
  gpu_ready = false;
  device = -1;
}

void Encoder::Impl::upload_layer_weights(const LayerHost& L, LayerStaging& st, hipStream_t stream) {
  auto up = [&](const LinearHost& src, LayerStaging::Slot& dst) {
    memcpy_h2d(dst.codes, src.codes.data(), src.codes.size(), stream);
    memcpy_h2d(dst.scale, src.scale.data(), src.scale.size() * sizeof(float), stream);
  };
  if (L.is_attn) {
    up(L.q_proj, st.q);
    up(L.k_proj, st.k);
    up(L.v_proj, st.v);
    up(L.o_proj, st.o);
  } else {
    up(L.in_proj_qkv, st.qkv);
    up(L.in_proj_z, st.z);
    up(L.in_proj_a, st.a);
    up(L.in_proj_b, st.b);
    up(L.out_proj, st.out_proj);
  }
  up(L.gate_proj, st.gate);
  up(L.up_proj, st.up);
  up(L.down_proj, st.down);
}

void Encoder::Impl::upload_layer_lora(const LayerLora& src, DevLayerLora& dst, hipStream_t stream) {
  const LoraPair* pairs[7] = {&src.q, &src.k, &src.v, &src.o, &src.gate, &src.up, &src.down};
  DevLora* dsts[7] = {&dst.q, &dst.k, &dst.v, &dst.o, &dst.gate, &dst.up, &dst.down};
  std::size_t need = 0;
  for (int i = 0; i < 7; ++i) {
    if (pairs[i] && !pairs[i]->empty()) need += pairs[i]->a.size() + pairs[i]->b.size();
  }
  if (need == 0) {
    for (DevLora* d : dsts) *d = {};
    return;
  }
  if (need > staging.lora_cap) {
    staging.lora.release();
    staging.lora.alloc(need);
    staging.lora_cap = need;
  }
  float* cur = staging.lora.ptr;
  for (int i = 0; i < 7; ++i) {
    const LoraPair* p = pairs[i];
    DevLora* d = dsts[i];
    if (!p || p->empty()) {
      *d = {};
      continue;
    }
    d->rank = p->rank;
    d->in_cols = p->in_cols;
    d->out_cols = p->out_cols;
    d->scale = p->scale;
    d->a = cur;
    memcpy_h2d(cur, p->a.data(), p->a.size() * sizeof(float), stream);
    cur += p->a.size();
    d->b = cur;
    memcpy_h2d(cur, p->b.data(), p->b.size() * sizeof(float), stream);
    cur += p->b.size();
  }
}

void Encoder::Impl::gemm_f32(const LayerStaging::Slot& slot, const LinearHost& src, const float* x, int rows, float* y,
                             std::int8_t* xq_codes, float* xq_scale, hipStream_t stream) {
  if (rows <= 0) return;
  if ((src.cols % 256) != 0)
    throw std::runtime_error("qwen35: linear cols " + std::to_string(src.cols) + " not divisible by 256");
  ops::convrot_quantize_f32(x, rows, src.cols, xq_codes, xq_scale, stream);
  linear::Coded cx{.codes = xq_codes, .scale = xq_scale, .rows = rows, .cols = src.cols};
  linear::Weight w{.codes = slot.codes, .scale = slot.scale, .rows = src.rows, .cols = src.cols};
  linear::int8::multiply_f32(cx, w, y, stream);
}

void Encoder::Impl::add_lora_f32(const DevLora& lora, const float* x, int rows, float* y, int y_cols, float* tmp,
                                 hipStream_t stream) {
  if (lora.empty() || rows <= 0) return;
  constexpr int max_rank = 64;
  if (lora.in_cols <= 0 || lora.out_cols != y_cols || lora.rank > max_rank)
    throw std::runtime_error("qwen35: LoRA shape mismatch");
  float* delta = tmp + std::size_t(rows) * max_rank;
  ops::linear_f32(x, lora.a, rows, lora.rank, lora.in_cols, tmp, stream);
  ops::linear_f32(tmp, lora.b, rows, y_cols, lora.rank, delta, stream);
  ops::add_scaled_stride_f32(y, delta, rows, y_cols, y_cols, 0, lora.scale, stream);
}

void Encoder::Impl::vision_gemm(const float* w, const float* bias, const float* x, int rows, int w_rows, int w_cols,
                                float* y, hipStream_t stream) {
  if (rows <= 0) return;
  linear::dense_gemm({.w = w,
                      .x = x,
                      .y = y,
                      .bias = bias,
                      .m = rows,
                      .n = w_rows,
                      .k = w_cols,
                      .ab_type = HIP_R_32F,
                      .cd_type = HIP_R_32F,
                      .compute = HIPBLAS_COMPUTE_32F,
                      .alpha = 1.0f,
                      .beta = 0.0f},
                     stream);
}

namespace {
void patch_yx_host(int local_r, int grid_w, int spatial_merge, int& py, int& px) {
  const int m2 = spatial_merge * spatial_merge;
  const int mw_blocks = grid_w / spatial_merge;
  const int b = local_r / m2;
  const int bh = b / mw_blocks;
  const int bw = b % mw_blocks;
  const int in_b = local_r % m2;
  py = bh * spatial_merge + (in_b / spatial_merge);
  px = bw * spatial_merge + (in_b % spatial_merge);
}
}  // namespace

std::vector<float> Encoder::Impl::run_vision(std::span<const Image> images, std::vector<int>& merged_counts,
                                             std::vector<int>& grids_h, std::vector<int>& grids_w,
                                             hipStream_t stream) {
  merged_counts.clear();
  grids_h.clear();
  grids_w.clear();
  if (images.empty()) return {};
  if (!load_vision || d_vis.blocks.empty())
    throw std::runtime_error("qwen35: vision weights are not loaded");
  ensure_gpu(stream);

  const int n_images = int(images.size());
  std::vector<int> all_segs(n_images + 1, 0);
  std::vector<int2> all_grids(n_images);
  int total_patches = 0;
  std::size_t max_rgb_bytes = 0;
  for (int i = 0; i < n_images; ++i) {
    const Image& img = images[i];
    if (!img.rgb || img.height <= 0 || img.width <= 0)
      throw std::runtime_error("qwen35: invalid vision image");
    const auto [hb, wb] = text_encoder::smart_resize(img.height, img.width, kPatch, kSpatialMerge);
    const int gh = hb / kPatch, gw = wb / kPatch;
    if (gh <= 0 || gw <= 0 || (gh % kSpatialMerge) != 0 || (gw % kSpatialMerge) != 0)
      throw std::runtime_error("qwen35: invalid vision patch grid");
    grids_h.push_back(gh);
    grids_w.push_back(gw);
    const int patches = gh * gw;
    merged_counts.push_back((gh / kSpatialMerge) * (gw / kSpatialMerge));
    all_segs[i] = total_patches;
    all_grids[std::size_t(i)] = make_int2(gh, gw);
    total_patches += patches;
    max_rgb_bytes = std::max(max_rgb_bytes, std::size_t(img.height) * img.width * 3);
  }
  all_segs[n_images] = total_patches;
  const int merged_total = total_patches / (kSpatialMerge * kSpatialMerge);
  constexpr int kPatchCols = 3 * kTemporalPatch * kPatch * kPatch;  // 1536

  DevBuf<int32_t> d_segs(n_images + 1);
  DevBuf<int2> d_grids(n_images);
  memcpy_h2d(d_segs.ptr, all_segs.data(), all_segs.size() * sizeof(int32_t), stream);
  memcpy_h2d(d_grids.ptr, all_grids.data(), all_grids.size() * sizeof(int2), stream);

  // Vision RoPE table [total_patches, 36] (row/col frequencies for the 72-dim split-half rotation).
  {
    constexpr int kHalf = kVisHeadDim / 2;  // 36
    constexpr int kQuarter = kHalf / 2;    // 18
    std::vector<float2> rope_host(std::size_t(total_patches) * kHalf);
    std::array<float, kQuarter> inv_freq{};
    for (int k = 0; k < kQuarter; ++k)
      inv_freq[std::size_t(k)] = float(1.0 / std::pow(10000.0, double(2 * k) / double(kHalf)));
    for (int i = 0; i < n_images; ++i) {
      const int gh = grids_h[std::size_t(i)], gw = grids_w[std::size_t(i)];
      const int patches = gh * gw;
      for (int r = 0; r < patches; ++r) {
        int py = 0, px = 0;
        patch_yx_host(r, gw, kSpatialMerge, py, px);
        const std::size_t base = std::size_t(all_segs[i] + r) * kHalf;
        for (int j = 0; j < kHalf; ++j) {
          const int k = (j < kQuarter) ? j : (j - kQuarter);
          const float pos = float((j < kQuarter) ? py : px);
          const double angle = double(inv_freq[std::size_t(k)] * pos);
          rope_host[base + std::size_t(j)] = make_float2(float(std::cos(angle)), float(std::sin(angle)));
        }
      }
    }
    DevBuf<float2> d_rope(rope_host.size());
    memcpy_h2d(d_rope.ptr, rope_host.data(), rope_host.size() * sizeof(float2), stream);

    DevBuf<uint8_t> rgb_stage(max_rgb_bytes);
    DevBuf<float> patches(std::size_t(total_patches) * kPatchCols);
    int patch_offset = 0;
    for (int i = 0; i < n_images; ++i) {
      const Image& img = images[i];
      const std::size_t bytes = std::size_t(img.height) * img.width * 3;
      memcpy_h2d(rgb_stage.ptr, img.rgb, bytes, stream);
      text_encoder::vision_ops::patchify_span(rgb_stage.ptr, img.height, img.width, rgb_stage.ptr, img.height,
                                              img.width, grids_h[std::size_t(i)], grids_w[std::size_t(i)], kPatch,
                                              kTemporalPatch, kSpatialMerge,
                                              patches.ptr + std::size_t(patch_offset) * kPatchCols, stream);
      patch_offset += grids_h[std::size_t(i)] * grids_w[std::size_t(i)];
    }

    DevBuf<float> x(std::size_t(total_patches) * kVisHidden);
    DevBuf<float> norm(std::size_t(total_patches) * kVisHidden);
    DevBuf<float> qkv(std::size_t(total_patches) * (3 * kVisHidden));
    DevBuf<float> attn(std::size_t(total_patches) * kVisHidden);
    DevBuf<float> proj(std::size_t(total_patches) * kVisHidden);
    DevBuf<float> fc1(std::size_t(total_patches) * kVisFfn);
    DevBuf<float> fc2(std::size_t(total_patches) * kVisHidden);
    constexpr int kMergedCols = kVisHidden * kSpatialMerge * kSpatialMerge;
    const auto block_lora_size = std::size_t(total_patches) * (64 + std::max(3 * kVisHidden, kVisFfn));
    const auto merge_lora_size = std::size_t(merged_total) * (64 + std::max(kMergedCols, kHidden));
    DevBuf<float> lora_tmp(std::max(block_lora_size, merge_lora_size));

    vision_gemm(d_vis.patch_w, d_vis.patch_b, patches.ptr, total_patches, kVisHidden, kPatchCols, x.ptr, stream);
    text_encoder::vision_ops::add_pos_embed(x.ptr, d_vis.pos, d_segs.ptr, d_grids.ptr, n_images, total_patches,
                                            kVisHidden, kPosGrid, kSpatialMerge, x.ptr, stream);

    for (int b = 0; b < kVisBlocks; ++b) {
      const DevVisionBlock& db = d_vis.blocks[std::size_t(b)];
      ops::layer_norm_f32(x.ptr, db.norm1_w, db.norm1_b, total_patches, kVisHidden, 1e-6f, norm.ptr, stream);
      vision_gemm(db.qkv_w, db.qkv_b, norm.ptr, total_patches, 3 * kVisHidden, kVisHidden, qkv.ptr, stream);
      add_lora_f32(db.qkv, norm.ptr, total_patches, qkv.ptr, 3 * kVisHidden, lora_tmp.ptr, stream);

      flash::Args fa{};
      fa.q = reinterpret_cast<__hip_bfloat16*>(qkv.ptr);
      fa.k = reinterpret_cast<__hip_bfloat16*>(qkv.ptr + kVisHidden);
      fa.v = reinterpret_cast<const __hip_bfloat16*>(qkv.ptr + 2 * kVisHidden);
      fa.row_stride = 3 * kVisHidden;
      fa.head_stride = kVisHeadDim;
      fa.kv_row_stride = 3 * kVisHidden;
      fa.kv_head_stride = kVisHeadDim;
      fa.rows = total_patches;
      fa.kv_rows = total_patches;
      fa.q_heads = kVisHeads;
      fa.kv_heads = kVisHeads;
      fa.head_dim = kVisHeadDim;
      fa.rope = d_rope.ptr;
      fa.rope_pairs = kVisHeadDim / 2;
      fa.mask = flash::Mask::full;
      fa.dtype = flash::Dtype::fp32;
      fa.segments = d_segs.ptr;
      fa.segment_count = n_images;
      fa.out = reinterpret_cast<__hip_bfloat16*>(attn.ptr);
      flash::attend(fa, stream);

      vision_gemm(db.proj_w, db.proj_b, attn.ptr, total_patches, kVisHidden, kVisHidden, proj.ptr, stream);
      add_lora_f32(db.proj, attn.ptr, total_patches, proj.ptr, kVisHidden, lora_tmp.ptr, stream);
      ops::add_f32(x.ptr, proj.ptr, std::size_t(total_patches) * kVisHidden, stream);

      ops::layer_norm_f32(x.ptr, db.norm2_w, db.norm2_b, total_patches, kVisHidden, 1e-6f, norm.ptr, stream);
      vision_gemm(db.fc1_w, db.fc1_b, norm.ptr, total_patches, kVisFfn, kVisHidden, fc1.ptr, stream);
      add_lora_f32(db.fc1, norm.ptr, total_patches, fc1.ptr, kVisFfn, lora_tmp.ptr, stream);
      ops::gelu_tanh_f32(fc1.ptr, std::size_t(total_patches) * kVisFfn, stream);
      vision_gemm(db.fc2_w, db.fc2_b, fc1.ptr, total_patches, kVisHidden, kVisFfn, fc2.ptr, stream);
      add_lora_f32(db.fc2, fc1.ptr, total_patches, fc2.ptr, kVisHidden, lora_tmp.ptr, stream);
      ops::add_f32(x.ptr, fc2.ptr, std::size_t(total_patches) * kVisHidden, stream);
    }

    // Merger: per-patch LayerNorm(1152), view [M, 4608], fc1 + gelu exact + fc2.
    ops::layer_norm_f32(x.ptr, d_vis.merger_norm_w, d_vis.merger_norm_b, total_patches, kVisHidden, 1e-6f, norm.ptr,
                         stream);
    DevBuf<float> mfc1(std::size_t(merged_total) * kMergedCols);
    DevBuf<float> out(std::size_t(merged_total) * kHidden);
    vision_gemm(d_vis.merger_fc1_w, d_vis.merger_fc1_b, norm.ptr, merged_total, kMergedCols, kMergedCols, mfc1.ptr,
                stream);
    add_lora_f32(d_vis.merger_fc1, norm.ptr, merged_total, mfc1.ptr, kMergedCols, lora_tmp.ptr, stream);
    ops::gelu_exact_f32(mfc1.ptr, std::size_t(merged_total) * kMergedCols, stream);
    vision_gemm(d_vis.merger_fc2_w, d_vis.merger_fc2_b, mfc1.ptr, merged_total, kHidden, kMergedCols, out.ptr, stream);
    add_lora_f32(d_vis.merger_fc2, mfc1.ptr, merged_total, out.ptr, kHidden, lora_tmp.ptr, stream);

    std::vector<float> host_out(std::size_t(merged_total) * kHidden);
    memcpy_d2h(host_out.data(), out.ptr, host_out.size() * sizeof(float), stream);
    return host_out;
  }
}

void Encoder::Impl::lm_forward(const std::vector<float>& initial_h, int rows, const std::vector<float>& positions,
                               std::vector<std::vector<float>>& donor_states, hipStream_t stream) {
  donor_states.assign(donor_resolved.size(), {});
  if (rows <= 0) return;
  if (initial_h.size() != std::size_t(rows) * kHidden)
    throw std::runtime_error("qwen35: initial hidden size mismatch");
  if (positions.size() < std::size_t(3) * rows)
    throw std::runtime_error("qwen35: positions size mismatch");
  ensure_gpu(stream);

  // Build the interleaved split-half mRoPE table with ROCm's FP32 math.
  DevBuf<float> d_positions(std::size_t(rows) * 3);
  DevBuf<float2> d_rope(std::size_t(rows) * (kRotaryDim / 2));
  memcpy_h2d(d_positions.ptr, positions.data(), std::size_t(rows) * 3 * sizeof(float), stream);
  ops::mrope_table_f32(d_positions.ptr, rows, d_rope.ptr, stream);

  DevBuf<float> h(std::size_t(rows) * kHidden);
  DevBuf<float> norm(std::size_t(rows) * kHidden);
  DevBuf<float> qg(std::size_t(rows) * (2 * kQHeads * kHeadDim));
  DevBuf<float> qbuf(std::size_t(rows) * (kQHeads * kHeadDim));
  DevBuf<float> gate(std::size_t(rows) * (kQHeads * kHeadDim));
  DevBuf<float> kbuf(std::size_t(rows) * (kKvHeads * kHeadDim));
  DevBuf<float> vbuf(std::size_t(rows) * (kKvHeads * kHeadDim));
  DevBuf<float> attn_out(std::size_t(rows) * (kQHeads * kHeadDim));
  DevBuf<float> qkv(std::size_t(rows) * kConvDim);
  DevBuf<float> z(std::size_t(rows) * kValueDim);
  DevBuf<float> abuf(std::size_t(rows) * kGdnHeads);
  DevBuf<float> bbuf(std::size_t(rows) * kGdnHeads);
  DevBuf<float> qnorm(std::size_t(rows) * kKeyDim);
  DevBuf<float> knorm(std::size_t(rows) * kKeyDim);
  DevBuf<float> gbuf(std::size_t(rows) * kGdnHeads);
  DevBuf<float> betabuf(std::size_t(rows) * kGdnHeads);
  DevBuf<float> gdn_out(std::size_t(rows) * kValueDim);
  DevBuf<float> gdn_scratch(ops::gdn_prefill_scratch_floats(rows, kGdnHeads));
  // Match the short FP32 SDPA math path without allocating a quadratic score
  // buffer for long prompts or many reference images.
  const bool math_prefill = rows <= 512;
  DevBuf<float> attn_scratch(math_prefill ? ops::causal_prefill_scratch_floats(rows, kQHeads, kHeadDim) : 0);
  const int mlp_chunk = std::min(rows, 256);
  DevBuf<float> m_norm(std::size_t(mlp_chunk) * kHidden);
  DevBuf<float> m_gate(std::size_t(mlp_chunk) * kFfn);
  DevBuf<float> m_up(std::size_t(mlp_chunk) * kFfn);
  DevBuf<float> m_act(std::size_t(mlp_chunk) * kFfn);
  DevBuf<float> m_down(std::size_t(mlp_chunk) * kHidden);
  std::size_t xq_max = std::max(std::size_t(rows) * kValueDim, std::size_t(mlp_chunk) * kFfn);
  DevBuf<std::int8_t> xq_codes(xq_max);
  DevBuf<float> xq_scale(std::size_t(std::max(rows, mlp_chunk)));
  const auto attn_lora_size = std::size_t(rows) * (64 + 2 * kQHeads * kHeadDim);
  const auto mlp_lora_size = std::size_t(mlp_chunk) * (64 + kFfn);
  DevBuf<float> lora_tmp(std::max(attn_lora_size, mlp_lora_size));

  memcpy_h2d(h.ptr, initial_h.data(), initial_h.size() * sizeof(float), stream);
  for (std::size_t d = 0; d < donor_resolved.size(); ++d)
    if (donor_resolved[d] == 0) donor_states[d] = initial_h;
  for (int li = 0; li < cfg.layers; ++li) {
    const LayerHost& L = layers[std::size_t(li)];
    const LayerNormPtrs& P = d_norm_ptrs[std::size_t(li)];
    upload_layer_weights(L, staging, stream);
    DevLayerLora lora_dev{};
    upload_layer_lora(L.lora, lora_dev, stream);
    if (L.is_attn) {
      ops::rms_norm_f32(h.ptr, P.ln1, rows, kHidden, cfg.rms_eps, norm.ptr, stream);
      gemm_f32(staging.q, L.q_proj, norm.ptr, rows, qg.ptr, xq_codes.ptr, xq_scale.ptr, stream);
      add_lora_f32(lora_dev.q, norm.ptr, rows, qg.ptr, 2 * kQHeads * kHeadDim, lora_tmp.ptr, stream);
      gemm_f32(staging.k, L.k_proj, norm.ptr, rows, kbuf.ptr, xq_codes.ptr, xq_scale.ptr, stream);
      add_lora_f32(lora_dev.k, norm.ptr, rows, kbuf.ptr, kKvHeads * kHeadDim, lora_tmp.ptr, stream);
      gemm_f32(staging.v, L.v_proj, norm.ptr, rows, vbuf.ptr, xq_codes.ptr, xq_scale.ptr, stream);
      add_lora_f32(lora_dev.v, norm.ptr, rows, vbuf.ptr, kKvHeads * kHeadDim, lora_tmp.ptr, stream);
      ops::split_q_gate_f32(qg.ptr, qbuf.ptr, gate.ptr, rows, kQHeads, kHeadDim, stream);
      ops::qk_norm_rope_f32(qbuf.ptr, kQHeads, kbuf.ptr, kKvHeads, rows, kHeadDim, kRotaryDim, P.qnorm, P.knorm,
                            d_rope.ptr, cfg.rms_eps, stream);
      if (math_prefill) {
        ops::causal_prefill_f32(qbuf.ptr, kbuf.ptr, vbuf.ptr, rows, kQHeads, kKvHeads, kHeadDim, attn_out.ptr,
                                attn_scratch.ptr, stream);
      } else {
        flash::Args fa{};
        fa.q = reinterpret_cast<__hip_bfloat16*>(qbuf.ptr);
        fa.k = reinterpret_cast<__hip_bfloat16*>(kbuf.ptr);
        fa.v = reinterpret_cast<const __hip_bfloat16*>(vbuf.ptr);
        fa.out = reinterpret_cast<__hip_bfloat16*>(attn_out.ptr);
        fa.row_stride = kQHeads * kHeadDim;
        fa.head_stride = kHeadDim;
        fa.kv_row_stride = kKvHeads * kHeadDim;
        fa.kv_head_stride = kHeadDim;
        fa.rows = rows;
        fa.kv_rows = rows;
        fa.q_heads = kQHeads;
        fa.kv_heads = kKvHeads;
        fa.head_dim = kHeadDim;
        fa.mask = flash::Mask::causal;
        fa.dtype = flash::Dtype::fp32;
        flash::attend(fa, stream);
      }
      ops::mul_sigmoid_f32(attn_out.ptr, gate.ptr, std::size_t(rows) * kQHeads * kHeadDim, stream);
      gemm_f32(staging.o, L.o_proj, attn_out.ptr, rows, norm.ptr, xq_codes.ptr, xq_scale.ptr, stream);
      add_lora_f32(lora_dev.o, attn_out.ptr, rows, norm.ptr, kHidden, lora_tmp.ptr, stream);
      ops::add_f32(h.ptr, norm.ptr, std::size_t(rows) * kHidden, stream);
    } else {
      ops::rms_norm_f32(h.ptr, P.ln1, rows, kHidden, cfg.rms_eps, norm.ptr, stream);
      gemm_f32(staging.qkv, L.in_proj_qkv, norm.ptr, rows, qkv.ptr, xq_codes.ptr, xq_scale.ptr, stream);
      gemm_f32(staging.z, L.in_proj_z, norm.ptr, rows, z.ptr, xq_codes.ptr, xq_scale.ptr, stream);
      gemm_f32(staging.a, L.in_proj_a, norm.ptr, rows, abuf.ptr, xq_codes.ptr, xq_scale.ptr, stream);
      gemm_f32(staging.b, L.in_proj_b, norm.ptr, rows, bbuf.ptr, xq_codes.ptr, xq_scale.ptr, stream);
      ops::conv1d_silu_f32(qkv.ptr, P.conv, rows, kConvDim, 4, qkv.ptr, stream);
      ops::gdn_prepare_f32(qkv.ptr, kConvDim, abuf.ptr, bbuf.ptr, P.a_log, P.dt_bias, rows, kKeyDim, kGdnHeads,
                           qnorm.ptr, knorm.ptr, gbuf.ptr, betabuf.ptr, stream);
      ops::gdn_prefill_f32(qnorm.ptr, knorm.ptr, qkv.ptr, kConvDim, gbuf.ptr, betabuf.ptr, rows, kKeyDim, kGdnHeads,
                          gdn_out.ptr, gdn_scratch.ptr, stream);
      ops::gated_rmsnorm_silu_f32(gdn_out.ptr, z.ptr, P.gdn_norm, rows * kGdnHeads, kGdnHeadDim, cfg.rms_eps, gdn_out.ptr,
                                  stream);
      gemm_f32(staging.out_proj, L.out_proj, gdn_out.ptr, rows, norm.ptr, xq_codes.ptr, xq_scale.ptr, stream);
      ops::add_f32(h.ptr, norm.ptr, std::size_t(rows) * kHidden, stream);
    }

    // MLP: post_attention_layernorm -> gate/up (+ LoRA) -> silu(gate)*up -> down (+ LoRA) -> residual.
    for (int begin = 0; begin < rows; begin += mlp_chunk) {
      const int n = std::min(mlp_chunk, rows - begin);
      float* hp = h.ptr + std::size_t(begin) * kHidden;
      ops::rms_norm_f32(hp, P.ln2, n, kHidden, cfg.rms_eps, m_norm.ptr, stream);
      gemm_f32(staging.gate, L.gate_proj, m_norm.ptr, n, m_gate.ptr, xq_codes.ptr, xq_scale.ptr, stream);
      add_lora_f32(lora_dev.gate, m_norm.ptr, n, m_gate.ptr, kFfn, lora_tmp.ptr, stream);
      gemm_f32(staging.up, L.up_proj, m_norm.ptr, n, m_up.ptr, xq_codes.ptr, xq_scale.ptr, stream);
      add_lora_f32(lora_dev.up, m_norm.ptr, n, m_up.ptr, kFfn, lora_tmp.ptr, stream);
      ops::swiglu_pair_f32(m_gate.ptr, m_up.ptr, m_act.ptr, n, kFfn, stream);
      gemm_f32(staging.down, L.down_proj, m_act.ptr, n, m_down.ptr, xq_codes.ptr, xq_scale.ptr, stream);
      add_lora_f32(lora_dev.down, m_act.ptr, n, m_down.ptr, kHidden, lora_tmp.ptr, stream);
      ops::add_f32(hp, m_down.ptr, std::size_t(n) * kHidden, stream);
    }

    for (std::size_t d = 0; d < donor_resolved.size(); ++d) {
      if (donor_resolved[d] == li + 1) {
        donor_states[d].resize(std::size_t(rows) * kHidden);
        memcpy_d2h(donor_states[d].data(), h.ptr, donor_states[d].size() * sizeof(float), stream);
      }
    }
  }
}

namespace {
struct ImageSpanInfo {
  int start = 0;
  int size = 0;
  int gh = 0, gw = 0;
};

std::string format_picture_label(const std::string& pattern, int idx) {
  std::string out = pattern.empty() ? std::string("<Picture %d>: ") : pattern;
  if (const std::size_t at = out.find("%d"); at != std::string::npos) out.replace(at, 2, std::to_string(idx));
  return out;
}
}  // namespace

PromptOutput Encoder::Impl::encode_prompt(const PromptInput& input, hipStream_t stream) {
  PromptOutput out;
  ensure_gpu(stream);
  if (input.prompt.empty() && input.images.empty()) return out;

  const int n_images = int(input.images.size());
  std::vector<int> merged_counts, grids_h, grids_w;
  std::vector<float> vision_feats;
  if (n_images > 0) {
    vision_feats = run_vision(input.images, merged_counts, grids_h, grids_w, stream);
  }

  // Exact H3 vision template: <Picture i>: <|vision_start|><|image_pad|><|vision_end|> per image,
  // concatenated, no BOS / chat template.
  std::string prefix_text;
  for (int i = 0; i < n_images; ++i) {
    const int idx = input.images[std::size_t(i)].label_index > 0 ? input.images[std::size_t(i)].label_index : (i + 1);
    prefix_text += format_picture_label(input.picture_label, idx);
    prefix_text += "<|vision_start|><|image_pad|><|vision_end|>";
  }
  std::vector<std::int32_t> prefix_ids;
  if (!prefix_text.empty()) prefix_ids = donor_tok.encode(prefix_text);

  // Forced Qwen-Segmentation prompt tokens.
  std::vector<std::int32_t> d_seq;
  std::vector<int> q_last;
  bool forced_applied = false;
  if (!input.prompt.empty()) {
    const std::vector<std::int32_t> q_ids = target_tok.encode(input.prompt);
    if (!q_ids.empty()) {
      forced_applied = true;
      for (std::int32_t qid : q_ids) {
        const std::string piece = target_tok.decode_token(qid);
        std::vector<std::int32_t> sub = donor_tok.encode(piece);
        if (sub.empty()) sub = donor_tok.encode(" ");
        if (sub.empty()) sub.push_back(0);
        d_seq.insert(d_seq.end(), sub.begin(), sub.end());
        q_last.push_back(int(d_seq.size()) - 1);
      }
    } else {
      d_seq = donor_tok.encode(input.prompt);
    }
  }

  std::vector<float> h_init;
  std::vector<ImageSpanInfo> spans;
  auto append_embed_row = [&](std::int32_t token_id) {
    if (token_id < 0 || token_id >= vocab)
      throw std::runtime_error("qwen35: token id out of range: " + std::to_string(token_id));
    const __hip_bfloat16* row = embed_table + std::size_t(token_id) * kHidden;
    const std::size_t at = h_init.size();
    h_init.resize(at + kHidden);
    for (int c = 0; c < kHidden; ++c) h_init[at + std::size_t(c)] = bf16_to_f32_bits(row[c]);
  };

  if (n_images > 0) {
    const std::int32_t image_pad_id = donor_tok.special_id("<|image_pad|>");
    std::size_t vis_row_off = 0;
    int img_idx = 0;
    for (std::int32_t id : prefix_ids) {
      if (id == image_pad_id) {
        if (img_idx >= n_images) throw std::runtime_error("qwen35: too many image placeholders");
        const int m = merged_counts[std::size_t(img_idx)];
        const int start = int(h_init.size() / kHidden);
        const std::size_t src_off = vis_row_off * kHidden;
        h_init.insert(h_init.end(), vision_feats.begin() + std::ptrdiff_t(src_off),
                      vision_feats.begin() + std::ptrdiff_t(src_off + std::size_t(m) * kHidden));
        spans.push_back({start, m, grids_h[std::size_t(img_idx)], grids_w[std::size_t(img_idx)]});
        vis_row_off += std::size_t(m);
        ++img_idx;
      } else {
        append_embed_row(id);
      }
    }
    if (img_idx != n_images) throw std::runtime_error("qwen35: missing image placeholders in vision prefix");
  } else if (!prefix_ids.empty()) {
    for (std::int32_t id : prefix_ids) append_embed_row(id);
  }

  const int pfx_len = int(h_init.size() / kHidden);
  const int text_start = pfx_len;
  for (std::int32_t id : d_seq) append_embed_row(id);
  const int rows = int(h_init.size() / kHidden);
  if (rows <= 0) return out;

  // Qwen2-VL / Qwen3.5 mRoPE position ids (exact qwen2vl_mrope_position_ids semantics).
  std::vector<float> positions(std::size_t(3) * rows, 0.0f);
  auto set_pos = [&](int axis, int r, float v) { positions[std::size_t(axis) * rows + r] = v; };
  if (spans.empty()) {
    for (int r = 0; r < rows; ++r) {
      const float p = float(r);
      set_pos(0, r, p);
      set_pos(1, r, p);
      set_pos(2, r, p);
    }
  } else {
    int offset = 0;
    bool first = true;
    for (const ImageSpanInfo& sp : spans) {
      const int start = sp.start, size = sp.size, end = start + size;
      if (first) {
        for (int r = 0; r < start; ++r) {
          const float p = float(r);
          set_pos(0, r, p);
          set_pos(1, r, p);
          set_pos(2, r, p);
        }
        first = false;
      }
      const int len_max = std::max(sp.gh, sp.gw) / 2;
      const int start_next = len_max + start;
      for (int r = end; r < rows; ++r) {
        const float p = float(start_next + offset + (r - end));
        set_pos(0, r, p);
        set_pos(1, r, p);
        set_pos(2, r, p);
      }
      const int max_h = sp.gh / 2, max_w = sp.gw / 2;
      if (max_h <= 0 || max_w <= 0 || max_h * max_w != size)
        throw std::runtime_error("qwen35: invalid image span grid for mRoPE");
      for (int k = 0; k < size; ++k) {
        set_pos(0, start + k, float(start + offset));
        set_pos(1, start + k, float(start + offset + (k / max_w)));
        set_pos(2, start + k, float(start + offset + (k % max_w)));
      }
      offset += len_max - size;
    }
  }

  std::vector<std::vector<float>> donor_states;
  lm_forward(h_init, rows, positions, donor_states, stream);

  std::vector<int> out_rows;
  if (!spans.empty()) {
    for (int r = 0; r < pfx_len; ++r) out_rows.push_back(r);
    if (forced_applied && !q_last.empty()) {
      for (int idx : q_last) out_rows.push_back(text_start + idx);
    } else {
      for (int r = pfx_len; r < rows; ++r) out_rows.push_back(r);
    }
  } else {
    if (forced_applied && !q_last.empty()) {
      for (int idx : q_last) out_rows.push_back(idx);
    } else {
      for (int r = 0; r < rows; ++r) out_rows.push_back(r);
    }
  }

  std::vector<std::uint8_t> donor_tags(std::size_t(rows), 1);
  if (!spans.empty()) {
    for (const ImageSpanInfo& sp : spans) {
      const int lo = std::max(0, sp.start - 1);
      const int hi = std::min(pfx_len - 1, sp.start + sp.size);
      for (int r = lo; r <= hi; ++r) donor_tags[std::size_t(r)] = 0;
    }
  }

  const int donor_hidden = int(donor_resolved.size()) * kHidden;
  std::vector<float> stacked(std::size_t(rows) * donor_hidden);
  for (std::size_t d = 0; d < donor_resolved.size(); ++d) {
    if (donor_states[d].size() != std::size_t(rows) * kHidden)
      throw std::runtime_error("qwen35: missing donor hidden state " + std::to_string(donor_resolved[d]));
    for (int r = 0; r < rows; ++r) {
      std::memcpy(stacked.data() + std::size_t(r) * donor_hidden + d * kHidden,
                  donor_states[d].data() + std::size_t(r) * kHidden, kHidden * sizeof(float));
    }
  }

  std::vector<float> projected;
  int out_hidden = cfg.target_hidden;
  if (plato) {
    projected = plato->project_f32(stacked, donor_tags);
    out_hidden = plato->target_hidden();
  } else {
    // No key: emulate the final Qwen35 hidden output (final RMSNorm with weight+1).
    if (donor_resolved.size() != 1) throw std::runtime_error("qwen35: --plato-key is required for multi-layer donor output");
    projected = std::move(stacked);
    out_hidden = kHidden;
    for (const int r : out_rows) {
      float* row = projected.data() + std::size_t(r) * kHidden;
      float ss = 0.0f;
      for (int c = 0; c < kHidden; ++c) ss += row[c] * row[c];
      const float inv = 1.0f / std::sqrt(ss / float(kHidden) + cfg.rms_eps);
      for (int c = 0; c < kHidden; ++c) row[c] = row[c] * inv * final_norm[std::size_t(c)];
    }
  }

  // ComfyUI projects the donor sequence before selecting forced-segmentation rows.
  std::vector<std::uint8_t> tags(out_rows.size());
  std::vector<float> mapped(out_rows.size() * std::size_t(out_hidden));
  for (std::size_t i = 0; i < out_rows.size(); ++i) {
    const auto source = std::size_t(out_rows[i]);
    tags[i] = donor_tags[source];
    std::memcpy(mapped.data() + i * out_hidden, projected.data() + source * out_hidden,
                std::size_t(out_hidden) * sizeof(float));
  }

  if (token0_sink.size() == std::size_t(out_hidden) && out_rows.size() >= 2) {
    const float* row0 = mapped.data();
    double ss = 0.0;
    for (int j = 0; j < out_hidden; ++j) ss += double(row0[j]) * double(row0[j]);
    const float rms = float(std::sqrt(ss / double(out_hidden)));
    if (rms < 50.0f) std::memcpy(mapped.data(), token0_sink.data(), std::size_t(out_hidden) * sizeof(float));
  }

  out.states.resize(out_rows.size() * std::size_t(out_hidden));
  for (std::size_t i = 0; i < out.states.size(); ++i) out.states[i] = f32_to_bf16_bits(mapped[i]);
  out.tags = std::move(tags);
  out.image_sizes = merged_counts;
  out.image_indices.clear();
  for (const ImageSpanInfo& sp : spans) out.image_indices.push_back(sp.start);
  out.template_rows = pfx_len;

  // Diagnostics: token ids of selected output rows (0 for prefix vision rows).
  out.token_ids.assign(out_rows.size(), 0);
  if (forced_applied) {
    const int base = spans.empty() ? 0 : pfx_len;
    for (std::size_t t = 0; t < q_last.size() && base + int(t) < int(out_rows.size()); ++t)
      out.token_ids[std::size_t(base) + t] = d_seq[std::size_t(q_last[t])];
  } else if (!d_seq.empty()) {
    const int base = spans.empty() ? 0 : pfx_len;
    for (std::size_t t = 0; t < d_seq.size() && base + int(t) < int(out_rows.size()); ++t)
      out.token_ids[std::size_t(base) + t] = d_seq[t];
  }
  return out;
}

std::vector<__hip_bfloat16> Encoder::Impl::encode_ids(std::span<const std::int32_t> ids, std::span<const Image> images,
                                                      std::span<const std::pair<int, int>> image_spans,
                                                      hipStream_t stream) {
  ensure_gpu(stream);
  const int n_images = int(images.size());
  if (n_images != int(image_spans.size()))
    throw std::invalid_argument("qwen35::encode_ids: images and image_spans sizes must match");
  std::vector<int> merged_counts, grids_h, grids_w;
  std::vector<float> vision_feats;
  if (n_images > 0) vision_feats = run_vision(images, merged_counts, grids_h, grids_w, stream);
  const int rows = int(ids.size());
  if (rows <= 0) return {};
  std::vector<float> h_init(std::size_t(rows) * kHidden);
  std::vector<std::uint8_t> is_vision(std::size_t(rows), 0);
  std::vector<ImageSpanInfo> spans;
  std::size_t vis_row_off = 0;
  for (int i = 0; i < n_images; ++i) {
    const int begin = image_spans[std::size_t(i)].first;
    const int count = image_spans[std::size_t(i)].second;
    if (begin < 0 || count != merged_counts[std::size_t(i)] || begin + count > rows)
      throw std::invalid_argument("qwen35::encode_ids: invalid vision span");
    for (int k = 0; k < count; ++k) {
      if (is_vision[std::size_t(begin + k)]) throw std::invalid_argument("qwen35::encode_ids: overlapping vision spans");
      is_vision[std::size_t(begin + k)] = 1;
      std::memcpy(h_init.data() + std::size_t(begin + k) * kHidden,
                  vision_feats.data() + (vis_row_off + std::size_t(k)) * kHidden, kHidden * sizeof(float));
    }
    spans.push_back({begin, count, grids_h[std::size_t(i)], grids_w[std::size_t(i)]});
    vis_row_off += std::size_t(count);
  }
  for (int r = 0; r < rows; ++r) {
    if (is_vision[std::size_t(r)]) continue;
    const std::int32_t id = ids[std::size_t(r)];
    if (id < 0 || id >= vocab) throw std::out_of_range("qwen35::encode_ids: token id out of range");
    const __hip_bfloat16* row = embed_table + std::size_t(id) * kHidden;
    for (int c = 0; c < kHidden; ++c)
      h_init[std::size_t(r) * kHidden + c] = bf16_to_f32_bits(row[c]);
  }
  std::vector<float> positions(std::size_t(3) * rows);
  if (spans.empty()) {
    for (int r = 0; r < rows; ++r) positions[r] = positions[rows + r] = positions[2 * rows + r] = float(r);
  } else {
    int offset = 0;
    bool first = true;
    auto set_pos = [&](int axis, int r, float v) { positions[std::size_t(axis) * rows + r] = v; };
    for (const ImageSpanInfo& sp : spans) {
      const int start = sp.start, size = sp.size, end = start + size;
      if (first) {
        for (int r = 0; r < start; ++r) set_pos(0, r, float(r)), set_pos(1, r, float(r)), set_pos(2, r, float(r));
        first = false;
      }
      const int len_max = std::max(sp.gh, sp.gw) / 2;
      const int start_next = len_max + start;
      for (int r = end; r < rows; ++r) {
        const float p = float(start_next + offset + (r - end));
        set_pos(0, r, p); set_pos(1, r, p); set_pos(2, r, p);
      }
      const int max_w = sp.gw / 2;
      if (max_w <= 0) throw std::runtime_error("qwen35::encode_ids: invalid grid");
      for (int k = 0; k < size; ++k) {
        set_pos(0, start + k, float(start + offset));
        set_pos(1, start + k, float(start + offset + (k / max_w)));
        set_pos(2, start + k, float(start + offset + (k % max_w)));
      }
      offset += len_max - size;
    }
  }
  const std::vector<int> saved_donors = donor_resolved;
  donor_resolved = {cfg.layers};
  std::vector<std::vector<float>> donor_states;
  lm_forward(h_init, rows, positions, donor_states, stream);
  donor_resolved = saved_donors;
  if (donor_states.empty() || donor_states[0].size() != std::size_t(rows) * kHidden)
    throw std::runtime_error("qwen35::encode_ids: missing final hidden state");
  std::vector<__hip_bfloat16> result(std::size_t(rows) * kHidden);
  for (int r = 0; r < rows; ++r) {
    const float* row = donor_states[0].data() + std::size_t(r) * kHidden;
    float ss = 0.0f;
    for (int c = 0; c < kHidden; ++c) ss += row[c] * row[c];
    const float inv = 1.0f / std::sqrt(ss / float(kHidden) + cfg.rms_eps);
    for (int c = 0; c < kHidden; ++c)
      result[std::size_t(r) * kHidden + c] = f32_to_bf16_bits(row[c] * inv * final_norm[std::size_t(c)]);
  }
  return result;
}

// ---- public API ----

bool is_qwen35_checkpoint(const Safetensors& st) {
  return st.has("model.language_model.layers.0.linear_attn.conv1d.weight") ||
         (st.has("model.language_model.embed_tokens.weight") &&
          st.has("model.language_model.layers.3.self_attn.q_proj.weight"));
}

std::size_t estimate_host_bytes(const Safetensors& st) {
  std::size_t total = 0;
  for (const std::string& name : st.names()) {
    constexpr std::string_view suffix = ".weight";
    if (name.size() <= suffix.size() || name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0)
      continue;
    const std::string srel = name.substr(0, name.size() - suffix.size()) + ".weight_s_rel";
    if (!st.has(srel)) continue;
    const TensorView& tv = st.at(name);
    if (tv.dtype != Dtype::i8 || tv.shape.size() != 2) continue;
    const std::size_t rows = static_cast<std::size_t>(tv.shape[0]);
    const std::size_t cols = static_cast<std::size_t>(tv.shape[1]) * 2;
    total += rows * cols + rows * sizeof(float);
  }
  return total + (std::size_t(64) << 20);
}

Encoder::Encoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Encoder::~Encoder() = default;

std::unique_ptr<Encoder> Encoder::load(const std::filesystem::path& checkpoint, const OpenOptions& opts) {
  return std::unique_ptr<Encoder>(new Encoder(std::make_unique<Impl>(checkpoint, opts)));
}

const Config& Encoder::config() const noexcept { return impl_->cfg; }
const text_encoder::Tokenizer& Encoder::tokenizer() const noexcept { return impl_->donor_tok; }
void Encoder::set_vram_budget(std::size_t bytes) noexcept { impl_->vram_budget = bytes; }
void Encoder::release_gpu() noexcept { impl_->release_gpu(); }
void Encoder::release_scratch() { impl_->release_gpu(); }
std::size_t Encoder::host_bytes() const noexcept { return impl_->host_weight_bytes; }
std::size_t Encoder::device_bytes() const noexcept { return 0; }

PromptOutput Encoder::encode_prompt(const PromptInput& input, hipStream_t stream) {
  return impl_->encode_prompt(input, stream);
}

std::vector<__hip_bfloat16> Encoder::encode_ids(std::span<const std::int32_t> ids, std::span<const Image> images,
                                               std::span<const std::pair<int, int>> image_spans, hipStream_t stream) {
  return impl_->encode_ids(ids, images, image_spans, stream);
}

}  // namespace tela::qwen35
