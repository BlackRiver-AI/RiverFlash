#include "hip/hip_runtime.h"
#pragma once

#include "core/arena.h"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace tela::model {

struct DwdOutput {
  std::vector<std::uint8_t> frames;
  int frame_count = 0, width = 0, height = 0;
};

class SolH3DWDHead {
 public:

  static int output_frames(int video_t);

  static int validate(const std::filesystem::path& path);
  static std::size_t working_set_bytes(const std::filesystem::path& path, int video_t, int video_h_lat, int video_w_lat);
  static std::unique_ptr<SolH3DWDHead> load(const std::filesystem::path& path, hipStream_t stream);

  ~SolH3DWDHead();
  SolH3DWDHead(const SolH3DWDHead&) = delete;
  SolH3DWDHead& operator=(const SolH3DWDHead&) = delete;

  DwdOutput decode(const __hip_bfloat16* video_h, const float* t_emb, int video_t, int video_h_lat, int video_w_lat,
                   Arena& scratch, hipStream_t stream) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  explicit SolH3DWDHead(std::unique_ptr<Impl> impl);
};

}
