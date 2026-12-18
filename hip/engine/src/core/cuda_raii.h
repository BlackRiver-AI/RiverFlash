#pragma once

#include "core/check.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <utility>

namespace tela::gpu {

class Stream {
 public:
  Stream() = default;
  explicit Stream(bool non_blocking, bool drain_on_destroy = false, bool high_priority = false)
      : drain_(drain_on_destroy) {
    if (high_priority) {
      int least = 0;
      int greatest = 0;
      CUDA_CHECK(hipDeviceGetStreamPriorityRange(&least, &greatest));
      const unsigned flags = non_blocking ? hipStreamNonBlocking : hipStreamDefault;
      CUDA_CHECK(hipStreamCreateWithPriority(&stream_, flags, greatest));
    } else if (non_blocking) {
      CUDA_CHECK(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
    } else {
      CUDA_CHECK(hipStreamCreate(&stream_));
    }
  }
  ~Stream() noexcept { reset(); }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  Stream(Stream&& o) noexcept : stream_(std::exchange(o.stream_, nullptr)), drain_(std::exchange(o.drain_, false)) {}
  Stream& operator=(Stream&& o) noexcept {
    if (this != &o) {
      reset();
      stream_ = std::exchange(o.stream_, nullptr);
      drain_ = std::exchange(o.drain_, false);
    }
    return *this;
  }

  static Stream create(bool non_blocking = true, bool drain_on_destroy = false, bool high_priority = false) {
    return Stream(non_blocking, drain_on_destroy, high_priority);
  }

  void reset() noexcept {
    if (stream_) {
      if (drain_) drain_teardown(stream_);
      hipStreamDestroy(stream_);
      stream_ = nullptr;
    }
    drain_ = false;
  }

  hipStream_t get() const noexcept { return stream_; }
  explicit operator bool() const noexcept { return stream_ != nullptr; }
  operator hipStream_t() const noexcept { return stream_; }

 private:
  hipStream_t stream_ = nullptr;
  bool drain_ = false;
};

class Event {
 public:
  Event() = default;
  explicit Event(unsigned flags) { CUDA_CHECK(hipEventCreateWithFlags(&event_, flags)); }
  ~Event() noexcept { reset(); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
  Event(Event&& o) noexcept : event_(std::exchange(o.event_, nullptr)) {}
  Event& operator=(Event&& o) noexcept {
    if (this != &o) {
      reset();
      event_ = std::exchange(o.event_, nullptr);
    }
    return *this;
  }

  static Event create(unsigned flags = hipEventDisableTiming) { return Event(flags); }

  void reset() noexcept {
    if (event_) {
      hipEventDestroy(event_);
      event_ = nullptr;
    }
  }

  void record(hipStream_t s) const {
    if (!event_) throw std::logic_error("gpu::Event::record: empty event");
    CUDA_CHECK(hipEventRecord(event_, s));
  }
  void wait_on(hipStream_t s) const {
    if (!event_) throw std::logic_error("gpu::Event::wait_on: empty event");
    CUDA_CHECK(hipStreamWaitEvent(s, event_));
  }
  void sync() const {
    if (!event_) throw std::logic_error("gpu::Event::sync: empty event");
    CUDA_CHECK(hipEventSynchronize(event_));
  }
  void sync_nothrow() const noexcept {
    if (event_) hipEventSynchronize(event_);
  }
  bool query() const {
    if (!event_) throw std::logic_error("gpu::Event::query: empty event");
    const hipError_t status = hipEventQuery(event_);
    if (status == hipSuccess) return true;
    if (status == hipErrorNotReady) return false;
    CUDA_CHECK(status);
    return false;
  }

  hipEvent_t get() const noexcept { return event_; }
  explicit operator bool() const noexcept { return event_ != nullptr; }
  operator hipEvent_t() const noexcept { return event_; }

 private:
  hipEvent_t event_ = nullptr;
};

inline void sync_download(const Event& ev) { ev.sync(); }
inline void sync_stage(const Event& ev) { ev.sync(); }
inline void sync_setup(const Event& ev) { ev.sync(); }
inline void sync_diagnostic(const Event& ev) { ev.sync(); }
inline void drain_teardown(const Event& ev) noexcept { ev.sync_nothrow(); }

class StreamSyncGuard {
 public:
  explicit StreamSyncGuard(hipStream_t s) noexcept : stream_(s) {}
  ~StreamSyncGuard() noexcept { sync(); }
  StreamSyncGuard(const StreamSyncGuard&) = delete;
  StreamSyncGuard& operator=(const StreamSyncGuard&) = delete;

  void dismiss() noexcept { synced_ = true; }
  void sync() noexcept {
    if (synced_) return;
    synced_ = true;
    hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream_, &st) == hipSuccess && st == hipStreamCaptureStatusNone)
      drain_teardown(stream_);
  }

 private:
  hipStream_t stream_ = nullptr;
  bool synced_ = false;
};

class DeviceGuard {
 public:
  explicit DeviceGuard(int device) {
    if (device < 0) return;
    CUDA_CHECK(hipGetDevice(&prev_));
    if (prev_ != device) { CUDA_CHECK(hipSetDevice(device)); switched_ = true; }
  }
  ~DeviceGuard() noexcept { if (switched_) (void)hipSetDevice(prev_); }
  DeviceGuard(const DeviceGuard&) = delete;
  DeviceGuard& operator=(const DeviceGuard&) = delete;
 private:
  int prev_ = -1;
  bool switched_ = false;
};

struct NothrowDeviceGuard {
  explicit NothrowDeviceGuard(int device) noexcept {
    if (device < 0) return;
    if (hipGetDevice(&prev_) != hipSuccess) {
      (void)hipGetLastError();
      return;
    }
    if (prev_ != device) {
      if (hipSetDevice(device) == hipSuccess) switched_ = true;
      else (void)hipGetLastError();
    }
  }
  ~NothrowDeviceGuard() noexcept {
    if (switched_) (void)hipSetDevice(prev_);
  }
  NothrowDeviceGuard(const NothrowDeviceGuard&) = delete;
  NothrowDeviceGuard& operator=(const NothrowDeviceGuard&) = delete;

 private:
  int prev_ = -1;
  bool switched_ = false;
};

inline void copy_d2d(void* dst, const void* src, std::size_t bytes, hipStream_t stream) {
  if (bytes == 0) return;
  CUDA_CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, stream));
}

}
