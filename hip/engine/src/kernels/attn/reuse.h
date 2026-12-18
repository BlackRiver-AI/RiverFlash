#include "hip/hip_runtime.h"
#pragma once

#include "kernels/attn/phases.h"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace tela::attn {

void extract_reuse_kv(const Source& src, int active_rows, int rows, int heads, __hip_bfloat16* reuse_kv,
                      hipStream_t stream);

void fill_reuse_qkv(const Source& src, int active_rows, int rows, int heads, const __hip_bfloat16* reuse_kv,
                    __hip_bfloat16* qkv, hipStream_t stream);

void compact_query_permutation(const std::int32_t* key_permutation, const std::int32_t* order, int rows,
                               int sparse_rows, int heads, int active_rows, std::int32_t* query_permutation,
                               hipStream_t stream);

}
