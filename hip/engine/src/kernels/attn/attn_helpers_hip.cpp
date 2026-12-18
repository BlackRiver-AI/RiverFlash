// Host-side attention helpers and explicit fail-fast stubs for the Spark /
// KV-reuse / chunked-QKV paths that are not ported to gfx1151 yet. The H3
// dense attention implementation lives in kernels/attn/attn_hip.cpp.
#include "hip/hip_runtime.h"
#include "kernels/attn/chunked.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/reuse.h"
#include "kernels/attn/spark/reblock.h"

#include "core/check.h"
#include "core/math.h"

#include <stdexcept>
#include <string>

namespace tela::attn {
namespace {

[[noreturn]] void no(const char* what) {
  throw std::runtime_error(std::string("RiverFlash HIP: ") + what +
                           " is not implemented on gfx1151; run dense attention with --spark off and reuse off");
}

}  // namespace

Source source(const Args& args, int queries) {
  const long long width = 1LL * args.heads * head_dim;
  if (args.q != nullptr) {
    const long long q_stride = args.q_row_stride > 0 ? args.q_row_stride : width;
    const long long kv_stride = args.kv_row_stride > 0 ? args.kv_row_stride : width;
    return {.q = args.q, .k = args.k, .v = args.v, .row_stride = q_stride, .head_stride = head_dim,
            .input = Input::normed, .q_norm = nullptr, .k_norm = nullptr, .rope = nullptr, .eps = 0.f,
            .queries = queries, .reuse_tail = false, .kv_row_stride = kv_stride};
  }
  return {.q = args.qkv, .k = args.qkv + width, .v = args.qkv + 2 * width, .row_stride = 3 * width,
          .head_stride = head_dim, .input = Input::qkv, .q_norm = args.q_norm, .k_norm = args.k_norm,
          .rope = args.rope, .eps = args.eps, .queries = queries, .reuse_tail = false,
          .kv_row_stride = 3 * width};
}

Shape pick_shape(Path, const Device&) { return Shape{8, 3}; }

std::size_t dense_bytes(Path, int, int) { return 0; }

DenseOperands carve_dense(Path, void*, int, int) { return {}; }

void prepare_dense(Path, const Source&, const std::int32_t*, int, int, const DenseOperands&, hipStream_t) {}

void run_dense(Path, const Source&, const std::int32_t*, int, int, const DenseOperands&, Shape, __hip_bfloat16*,
               hipStream_t, int, int) {
  no("legacy split dense attention helpers");
}

void extract_reuse_kv(const Source&, int, int, int, __hip_bfloat16*, hipStream_t) {
  no("KV reuse (extract_reuse_kv)");
}

void fill_reuse_qkv(const Source&, int, int, int, const __hip_bfloat16*, __hip_bfloat16*, hipStream_t) {
  no("KV reuse (fill_reuse_qkv)");
}

void compact_query_permutation(const std::int32_t*, const std::int32_t*, int, int, int, int, std::int32_t*,
                               hipStream_t) {
  no("Spark reblock query compaction");
}

namespace chunked {

std::size_t dense_workspace_bytes(Path, int rows, int heads, bool unaliased) {
  const std::size_t q_bytes = round_up(std::size_t(heads) * std::size_t(rows) * head_dim, std::size_t(256));
  const std::size_t qs_bytes = round_up(std::size_t(heads) * std::size_t(rows) * sizeof(float), std::size_t(256));
  const std::size_t v_tmp = unaliased ? round_up(std::size_t(rows) * heads * head_dim * sizeof(__hip_bfloat16), std::size_t(256)) : 0;
  return q_bytes + qs_bytes + v_tmp;
}

std::size_t spark_workspace_bytes(int, int, int, bool) {
  no("chunked QKV attention (spark_workspace_bytes); set --qkv-chunk off");
}

void extract_reuse_kv_chunk(const QkvChunkView&, const __hip_bfloat16*, const __hip_bfloat16*, float, int, int, int,
                            int, int, __hip_bfloat16*, hipStream_t, int, int) {
  no("chunked KV reuse (extract_reuse_kv_chunk)");
}

DenseCtx dense_begin(Path, int, int, int, bool, void*, const std::int32_t*, const std::int32_t*, const __hip_bfloat16*,
                     const __hip_bfloat16*, const __hip_bfloat16*, float, __hip_bfloat16*, float*, float*, float*,
                     hipStream_t, bool, int, int) {
  no("chunked QKV attention (dense_begin); set --qkv-chunk off");
}

void dense_consume_chunk(const DenseCtx&, const QkvChunkView&, int, int, hipStream_t) {
  no("chunked QKV attention (dense_consume_chunk); set --qkv-chunk off");
}

void dense_consume_reuse_tail(const DenseCtx&, const __hip_bfloat16*, hipStream_t) {
  no("chunked QKV attention (dense_consume_reuse_tail); set --qkv-chunk off");
}

void dense_finish_and_run(const DenseCtx&, Shape, __hip_bfloat16*, hipStream_t, int) {
  no("chunked QKV attention (dense_finish_and_run); set --qkv-chunk off");
}

SparkCtx spark_begin(Path, int, int, int, int, float, bool, bool, void*, __hip_bfloat16*, const std::int32_t*,
                     const std::int32_t*, const std::int32_t*, int, std::int32_t*, std::int32_t*, const __hip_bfloat16*,
                     const __hip_bfloat16*, const __hip_bfloat16*, float, float*, float*, float*, hipStream_t, bool,
                     int, int) {
  no("Spark chunked attention (spark_begin)");
}

void spark_consume_chunk(const SparkCtx&, const QkvChunkView&, int, int, hipStream_t) {
  no("Spark chunked attention (spark_consume_chunk)");
}

void spark_consume_reuse_tail(const SparkCtx&, const __hip_bfloat16*, hipStream_t) {
  no("Spark chunked attention (spark_consume_reuse_tail)");
}

void spark_even_reblock(const SparkCtx&, hipStream_t) { no("Spark attention (spark_even_reblock)"); }

void spark_finish_and_run(const SparkCtx&, __hip_bfloat16*, hipStream_t, int) {
  no("Spark attention (spark_finish_and_run)");
}

}  // namespace chunked

std::size_t spark_bytes(int, int) { no("Spark attention (spark_bytes)"); }

std::vector<std::int32_t> hilbert_samples(std::array<int, 3>) { no("Spark hilbert_samples"); }

std::size_t reblock_bytes(int, int) { no("Spark reblock_bytes"); }

void fit_factor(const Source&, const Domain&, __hip_bfloat16*, hipStream_t) { no("Spark fit_factor"); }

void reblock(const Source&, const Domain&, const __hip_bfloat16*, void*, std::int32_t*, std::int32_t*, hipStream_t) {
  no("Spark reblock");
}

void reblock_chunked(const __hip_bfloat16*, const std::int8_t*, const float*, const Domain&, void*, std::int32_t*,
                     hipStream_t) {
  no("Spark reblock_chunked");
}

}  // namespace tela::attn
