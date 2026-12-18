#include "core/safetensors.h"

#include <cstdio>

int main() {
  const char* path = "native/assets/qwen3vl-act-scales.safetensors";
  tela::Safetensors file(path);
  std::printf("file: %s\ntensors: %zu  bytes: %zu  shards: %zu\n",
              path, file.names().size(), file.total_bytes(), file.shard_count());
  for (const auto& name : file.names()) {
    const auto& v = file.at(name);
    std::printf("  %-60s %-6s [", name.c_str(), tela::dtype_name(v.dtype));
    for (std::size_t i = 0; i < v.shape.size(); ++i) std::printf("%s%lld", i ? "," : "", (long long)v.shape[i]);
    std::printf("]\n");
  }
  return 0;
}
