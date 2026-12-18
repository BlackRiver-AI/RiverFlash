#include "hip/hip_runtime.h"
#pragma once

#include "core/check.h"
#include "core/perf.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <utility>
#include <variant>
#include <vector>

namespace tela::model {

inline constexpr std::size_t k_max_graph_entries = 4;
inline constexpr std::size_t k_max_warm_shapes = 16;

enum class GraphReplay : std::uint8_t { hit, captured, fallback };

struct GraphCaptureResult {
  GraphReplay status = GraphReplay::fallback;
  const char* error = nullptr;
};

namespace detail {

bool is_capture_exception(const std::exception& e) noexcept;

struct CaptureGuard {
  hipStream_t stream = nullptr;
  bool active = false;

  explicit CaptureGuard(hipStream_t s) noexcept : stream(s), active(true) {}
  ~CaptureGuard() noexcept {
    if (!active) return;
    hipGraph_t discarded = nullptr;
    (void)hipStreamEndCapture(stream, &discarded);
    if (discarded) hipGraphDestroy(discarded);
    (void)hipGetLastError();
  }
  CaptureGuard(const CaptureGuard&) = delete;
  CaptureGuard& operator=(const CaptureGuard&) = delete;
  void disarm() noexcept { active = false; }
};

struct GraphHandle {
  hipGraph_t graph = nullptr;
  GraphHandle() = default;
  ~GraphHandle() noexcept {
    if (graph) hipGraphDestroy(graph);
  }
  GraphHandle(const GraphHandle&) = delete;
  GraphHandle& operator=(const GraphHandle&) = delete;
};

struct GraphExecHandle {
  hipGraphExec_t exec = nullptr;
  GraphExecHandle() = default;
  ~GraphExecHandle() noexcept {
    if (exec) hipGraphExecDestroy(exec);
  }
  GraphExecHandle(const GraphExecHandle&) = delete;
  GraphExecHandle& operator=(const GraphExecHandle&) = delete;
  hipGraphExec_t release() noexcept { return std::exchange(exec, nullptr); }
};

}

template <class Key, class Payload = std::monostate>
struct GraphCacheEntry {
  Key key{};
  hipGraphExec_t exec = nullptr;
  Payload payload{};
  int node_count = 0;
  std::size_t pdl_launches = 0;
  std::uint64_t last_use = 0;
};

template <class Key, class Payload = std::monostate, std::size_t MaxEntries = k_max_graph_entries,
          class WarmKey = std::monostate, std::size_t MaxWarmShapes = k_max_warm_shapes>
struct GraphCache {
  std::vector<GraphCacheEntry<Key, Payload>> entries;
  std::vector<WarmKey> warmed_shapes;
  std::uint64_t clock = 0;

  GraphCache() = default;
  ~GraphCache() noexcept { clear(); }
  GraphCache(const GraphCache&) = delete;
  GraphCache& operator=(const GraphCache&) = delete;

  bool contains(const Key& key) const {
    return std::any_of(entries.begin(), entries.end(), [&](const auto& e) { return e.key == key; });
  }

  GraphCacheEntry<Key, Payload>* find(const Key& key) {
    for (auto& entry : entries) {
      if (entry.key == key) {
        entry.last_use = ++clock;
        return &entry;
      }
    }
    return nullptr;
  }

  GraphCacheEntry<Key, Payload>& insert(const Key& key, hipGraphExec_t exec, Payload payload = {},
                                        int node_count = 0, std::size_t pdl_launches = 0) {
    if (entries.size() >= MaxEntries) {
      auto victim = std::min_element(entries.begin(), entries.end(),
                                     [](const auto& a, const auto& b) { return a.last_use < b.last_use; });
      if (victim->exec) hipGraphExecDestroy(victim->exec);
      entries.erase(victim);
    }
    entries.push_back(GraphCacheEntry<Key, Payload>{key, exec, std::move(payload), node_count, pdl_launches, ++clock});
    return entries.back();
  }

  bool is_warmed(const WarmKey& shape) const {
    return std::find(warmed_shapes.begin(), warmed_shapes.end(), shape) != warmed_shapes.end();
  }

  void mark_warmed(const WarmKey& shape) {
    if (is_warmed(shape)) return;
    if (warmed_shapes.size() >= MaxWarmShapes) warmed_shapes.erase(warmed_shapes.begin());
    warmed_shapes.push_back(shape);
  }

  template <class Pred>
  void evict_if(Pred&& pred) noexcept {
    for (auto it = entries.begin(); it != entries.end();) {
      if (pred(*it)) {
        if (it->exec) hipGraphExecDestroy(it->exec);
        it = entries.erase(it);
      } else {
        ++it;
      }
    }
  }

  void clear() noexcept {
    for (auto& entry : entries) {
      if (entry.exec) {
        hipGraphExecDestroy(entry.exec);
        entry.exec = nullptr;
      }
    }
    entries.clear();
    warmed_shapes.clear();
    clock = 0;
  }
};

template <class Key, class Payload, std::size_t MaxEntries, class WarmKey, std::size_t MaxWarmShapes,
          class RunFn, class MakePayloadFn>
GraphCaptureResult capture_or_replay(GraphCache<Key, Payload, MaxEntries, WarmKey, MaxWarmShapes>& cache,
                                     const Key& key, hipStream_t stream, RunFn&& run_capture,
                                     MakePayloadFn&& make_payload,
                                     GraphCacheEntry<Key, Payload>** out_entry = nullptr,
                                     bool record_cuda_graph = true) {
  if (auto* hit = cache.find(key)) {
    CUDA_CHECK(hipGraphLaunch(hit->exec, stream));
    if (hit->pdl_launches > 0) perf::state().pdl.record_launch(hit->pdl_launches);
    if (record_cuda_graph) perf::state().record_graph_replay(hit->node_count);
    if (out_entry) *out_entry = hit;
    return {GraphReplay::hit, nullptr};
  }
  const hipError_t begin_err = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
  if (begin_err != hipSuccess) {
    (void)hipGetLastError();
    if (record_cuda_graph) perf::state().record_graph_off(perf::k_off_capture_failed);
    return {GraphReplay::fallback, hipGetErrorName(begin_err)};
  }

  const std::size_t pdl_before = perf::state().pdl.launches.load(std::memory_order_acquire);
  ScopeGuard pdl_rollback([pdl_before] { perf::state().pdl.launches.store(pdl_before, std::memory_order_release); });

  detail::GraphHandle captured;
  hipError_t end_err = hipSuccess;
  {
    detail::CaptureGuard cap_guard(stream);
    try {
      run_capture();
    } catch (const std::exception& e) {
      hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
      (void)hipStreamGetCaptureInfo(stream, &cap_status, nullptr);
      if (cap_status != hipStreamCaptureStatusInvalidated && !detail::is_capture_exception(e)) throw;
      cap_guard.disarm();
      hipGraph_t discarded = nullptr;
      end_err = hipStreamEndCapture(stream, &discarded);
      if (discarded) hipGraphDestroy(discarded);
      (void)hipGetLastError();
      if (record_cuda_graph) perf::state().record_graph_off(perf::k_off_capture_failed);
      return {GraphReplay::fallback, end_err != hipSuccess ? hipGetErrorName(end_err) : "capture_error"};
    }
    cap_guard.disarm();
    end_err = hipStreamEndCapture(stream, &captured.graph);
  }
  if (end_err != hipSuccess || captured.graph == nullptr) {
    (void)hipGetLastError();
    if (record_cuda_graph) perf::state().record_graph_off(perf::k_off_capture_failed);
    return {GraphReplay::fallback, hipGetErrorName(end_err)};
  }

  std::size_t raw_nodes = 0;
  if (hipGraphGetNodes(captured.graph, nullptr, &raw_nodes) != hipSuccess) {
    (void)hipGetLastError();
    raw_nodes = 0;
  }

  detail::GraphExecHandle exec_guard;
  hipGraphNode_t error_node = nullptr;
  const hipError_t inst_err = hipGraphInstantiate(&exec_guard.exec, captured.graph, &error_node, nullptr, 0);
  if (inst_err != hipSuccess || exec_guard.exec == nullptr) {
    (void)hipGetLastError();
    if (record_cuda_graph) perf::state().record_graph_off(perf::k_off_capture_failed);
    return {GraphReplay::fallback, hipGetErrorName(inst_err)};
  }

  const std::size_t pdl_after = perf::state().pdl.launches.load(std::memory_order_acquire);
  const std::size_t pdl_delta = pdl_after >= pdl_before ? (pdl_after - pdl_before) : 0;
  auto& inserted = cache.insert(key, exec_guard.exec, make_payload(), static_cast<int>(raw_nodes), pdl_delta);
  const hipGraphExec_t exec = exec_guard.release();
  CUDA_CHECK(hipGraphLaunch(exec, stream));
  pdl_rollback.dismiss();
  if (record_cuda_graph) perf::state().record_graph_capture(inserted.node_count);
  if (out_entry) *out_entry = &inserted;
  return {GraphReplay::captured, nullptr};
}

template <class Key, class Payload, std::size_t MaxEntries, class WarmKey, std::size_t MaxWarmShapes, class RunFn>
GraphCaptureResult capture_or_replay(GraphCache<Key, Payload, MaxEntries, WarmKey, MaxWarmShapes>& cache,
                                     const Key& key, hipStream_t stream, RunFn&& run_capture,
                                     bool record_cuda_graph = true) {
  return capture_or_replay(cache, key, stream, std::forward<RunFn>(run_capture), [] { return Payload{}; },
                           static_cast<GraphCacheEntry<Key, Payload>**>(nullptr), record_cuda_graph);
}

}
