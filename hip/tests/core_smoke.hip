#include "core/safetensors.h"

#include <cstdio>

int main(int argc, char** argv) {
  const char* path = argc > 1 ? argv[1] : "native/assets/qwen3vl-act-scales.safetensors";
  tela::Safetensors file(path);
  std::printf("file: %s\ntensors: %zu  bytes: %zu  shards: %zu\n",
              path, file.names().size(), file.total_bytes(), file.shard_count());
  std::size_t shown = 0;
  for (const auto& name : file.names()) {
    if (shown++ >= 12) break;
    const auto& v = file.at(name);
    std::printf("  %-64s %-6s [", name.c_str(), tela::dtype_name(v.dtype));
    for (std::size_t i = 0; i < v.shape.size(); ++i) std::printf("%s%lld", i ? "," : "", (long long)v.shape[i]);
    std::printf("]\n");
  }
  return 0;
}
