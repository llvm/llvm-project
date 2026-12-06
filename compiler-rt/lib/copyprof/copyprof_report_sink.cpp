//===-- copyprof_report_sink.cpp ------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// This file implements the background reporting sink for CopyProf, managing
/// asynchronous flushing of buffered reports to configured backends.
///
//===----------------------------------------------------------------------===//

#include "copyprof_report_sink.h"

#include <pthread.h>

#include "copyprof_report.h"
#include "copyprof_report_backend.h"
#include "copyprof_report_buffer.h"
#include "sanitizer_common/sanitizer_allocator_internal.h"
#include "sanitizer_common/sanitizer_common.h"
#include "sanitizer_common/sanitizer_internal_defs.h"
#include "sanitizer_common/sanitizer_list.h"
#include "sanitizer_common/sanitizer_mutex.h"
#include "sanitizer_common/sanitizer_placement_new.h"
#include "sanitizer_common/sanitizer_thread_safety.h"

namespace __copyprof {
namespace {

// Number of buffers mapped together in a single `mmap` call. Arbitrary.
constexpr int kBufferBatchSize = 16;
// Balancing buffer-swap lock frequency against per-thread memory usage.
// Arbitrary.
constexpr usize kReportsPerBuffer = 512;
constexpr usize kReportBufferByteSize =
    sizeof(ReportBuffer) + sizeof(CopyProfReport) * kReportsPerBuffer;
static_assert(kReportBufferByteSize % alignof(ReportBuffer) == 0);

IntrusiveList<ReportBuffer> AllocateBuffers() {
  IntrusiveList<ReportBuffer> buffers;
  // `IntrusiveList` has no c'tor so it must be initialized manually.
  buffers.clear();
  usize mapping_size =
      RoundUpTo(kBufferBatchSize * kReportBufferByteSize, GetPageSizeCached());
  char* mem =
      static_cast<char*>(MmapOrDie(mapping_size, "CopyProfReportBuffer"));
  for (int i = 0; i < kBufferBatchSize; ++i) {
    buffers.push_front(new (mem + i * kReportBufferByteSize) ReportBuffer(
        kReportBufferByteSize - sizeof(ReportBuffer)));
  }
  return buffers;
}

// There's no portable way to check whether `pthread_t` points to a valid
// thread handle so use this wrapper to express optionality.
class PthreadHandle {
 public:
  PthreadHandle() = default;
  explicit PthreadHandle(pthread_t handle) : handle_(handle), is_valid_(true) {}
  bool IsValid() const { return is_valid_; }
  pthread_t Handle() const { return handle_; }

 private:
  pthread_t handle_ = {};
  bool is_valid_ = false;
};

// Used for allocating new buffers and for returning full buffers. The
// background thread flushes returned buffers to move printing of reports out of
// the critical path. `AcquireReportBuffer` and `ReturnReportBuffer` are
// the only thread-safe methods. All other methods may only be called from the
// main thread (typically at startup or when the application exits).
//
// The only instance is `g_sink`. It is never destroyed, so threads can use it
// at any time, even before `Enable` or after `Disable`. While the sink isn't
// accepting reports, it hands out no buffers and recycles returned buffers
// without flushing them.
class ReportSink {
 public:
  // Constant-initializes the sink so that it can be used before the runtime is
  // initialized.
  constexpr ReportSink() = default;

  // Acquires a buffer to store CopyProf reports in, or returns `nullptr` if
  // the sink isn't accepting reports.
  // Must be returned before program exit, otherwise it won't be part of the
  // CopyProf output.
  ReportBuffer* AcquireReportBuffer();
  // Queues `buffer` for flushing if the sink is accepting reports. Otherwise,
  // drops the buffer's reports and recycles it.
  void ReturnReportBuffer(ReportBuffer* buffer);

  // Takes ownership of `backend` and starts accepting reports. The background
  // thread that flushes returned buffers is spawned lazily on the first
  // returned buffer, avoiding thread creation during early runtime
  // initialization.
  void Enable(ReportBackend* backend);
  // Stops accepting reports, flushes pending reports if any, and blocks until
  // the background thread has exited (if one was started). Does nothing if the
  // sink isn't enabled.
  void Disable();

 private:
  friend void* ThreadStart(void* arg);

  void StartBackgroundThreadLocked() SANITIZER_REQUIRES(mutex_);
  ReportBuffer* GetBufferLocked() SANITIZER_REQUIRES(mutex_);
  void BackgroundThread();

  // Used to lock access to the buffer lists, `accepting_`, and
  // `thread_handle_`.
  Mutex mutex_;
  // Whether the sink hands out buffers and flushes returned ones.
  bool accepting_ SANITIZER_GUARDED_BY(mutex_) = false;
  // Contains `ReportBuffer`s available to user threads.
  IntrusiveList<ReportBuffer> available_buffers_
      SANITIZER_GUARDED_BY(mutex_) = {};
  // Contains `ReportBuffer`s that have been returned but not flushed yet.
  IntrusiveList<ReportBuffer> pending_flush_buffers_
      SANITIZER_GUARDED_BY(mutex_) = {};

  PthreadHandle thread_handle_ SANITIZER_GUARDED_BY(mutex_);
  Semaphore flush_semaphore_;
  ReportBackend* backend_ = nullptr;
};

// Constant-initialized and trivially destructible, so it's usable from before
// the runtime is initialized until the process terminates.
ReportSink g_sink;

// Returns an available buffer or `nullptr` if none exists.
ReportBuffer* ReportSink::GetBufferLocked() {
  if (available_buffers_.empty()) {
    return nullptr;
  }
  ReportBuffer* buffer = available_buffers_.front();
  available_buffers_.pop_front();
  return buffer;
}

void* ThreadStart(void* arg) {
  static_cast<ReportSink*>(arg)->BackgroundThread();
  return nullptr;
}

void ReportSink::StartBackgroundThreadLocked() {
  pthread_t handle;
  CHECK_EQ(pthread_create(&handle, /*attr=*/nullptr, ThreadStart, this), 0);
  thread_handle_ = PthreadHandle(handle);
}

void ReportSink::Enable(ReportBackend* backend) {
  CHECK(backend != nullptr);
  CHECK(backend_ == nullptr);
  backend_ = backend;

  Lock lock(&mutex_);
  CHECK(!thread_handle_.IsValid());
  // Allocate the first batch up front so that the first reports don't have to.
  if (available_buffers_.empty()) {
    IntrusiveList<ReportBuffer> buffers = AllocateBuffers();
    available_buffers_.append_front(&buffers);
  }
  accepting_ = true;
}

void ReportSink::Disable() {
  if (backend_ == nullptr) {
    return;
  }
  PthreadHandle thread_to_join;
  {
    Lock lock(&mutex_);
    accepting_ = false;
    thread_to_join = thread_handle_;
    thread_handle_ = {};
  }
  if (thread_to_join.IsValid()) {
    flush_semaphore_.Post();
    CHECK_EQ(pthread_join(thread_to_join.Handle(), /*retval=*/nullptr), 0);
  }
  backend_->Finalize();
  InternalFree(backend_);
  backend_ = nullptr;
}

void ReportSink::BackgroundThread() {
  // Flushes pending buffers as they are returned, blocking on the semaphore
  // when none are queued, and exits once the sink is disabled and drained.
  while (true) {
    ReportBuffer* buffer = nullptr;
    {
      Lock lock(&mutex_);
      if (!pending_flush_buffers_.empty()) {
        buffer = pending_flush_buffers_.front();
        pending_flush_buffers_.pop_front();
      } else if (!accepting_) {
        return;
      }
    }
    if (buffer != nullptr) {
      backend_->Flush(buffer);
      buffer->Reset();
      Lock lock(&mutex_);
      available_buffers_.push_front(buffer);
    } else {
      flush_semaphore_.Wait();
    }
  }
}

ReportBuffer* ReportSink::AcquireReportBuffer() {
  {
    Lock lock(&mutex_);
    if (!accepting_) {
      return nullptr;
    }
    if (ReportBuffer* buffer = GetBufferLocked(); buffer != nullptr) {
      return buffer;
    }
  }
  // Slow path: allocate new buffers but avoid holding the lock while mapping
  // memory.
  IntrusiveList<ReportBuffer> new_buffers = AllocateBuffers();
  Lock lock(&mutex_);
  available_buffers_.append_front(&new_buffers);
  // The sink may have stopped accepting reports in the meantime.
  return accepting_ ? GetBufferLocked() : nullptr;
}

void ReportSink::ReturnReportBuffer(ReportBuffer* buffer) {
  Lock lock(&mutex_);
  if (accepting_) {
    pending_flush_buffers_.push_back(buffer);
    if (!thread_handle_.IsValid()) {
      StartBackgroundThreadLocked();
    }
    flush_semaphore_.Post();
    return;
  }
  buffer->Reset();
  available_buffers_.push_front(buffer);
}

}  // namespace

ReportBuffer* AcquireReportBuffer() { return g_sink.AcquireReportBuffer(); }

void ReturnReportBuffer(ReportBuffer* buffer) {
  if (buffer != nullptr) {
    g_sink.ReturnReportBuffer(buffer);
  }
}

void EnableBackgroundFlushing(ReportBackend* backend) {
  g_sink.Enable(backend);
}

void DisableBackgroundFlushing() { g_sink.Disable(); }

}  // namespace __copyprof
