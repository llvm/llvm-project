//===-- lib/cuda/graph.cpp --------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "flang/Runtime/CUDA/graph.h"
#include "flang-rt/runtime/lock.h"
#include "flang-rt/runtime/memory.h"
#include "flang-rt/runtime/terminator.h"
#include "flang/Runtime/CUDA/allocatable.h"

#include <atomic>
#include <cstdint>

namespace Fortran::runtime::cuda {

namespace {

// A block of memory, such as a descriptor, whose release was postponed: kernel
// launches captured into graphs may still read it.
struct KeptBlock {
  void *ptr;
  void (*freeFn)(void *);
  int holders{0}; // captures and graphs that still need the block
  std::uint64_t devices{0}; // devices whose kernels may read the block
  bool forever{false}; // needed by a graph that is not known
  KeptBlock *nextReady{nullptr};
};

struct KeptLink {
  KeptBlock *block;
  KeptLink *next;
};

// A stream capture, then the graph it produced.
struct CaptureRecord {
  cudaStream_t stream; // while capturing
  int device; // device of the stream, negative if not known
  CaptureRecord *next;
  cudaGraph_t graph{nullptr}; // once captured, until the graph is destroyed
  int users{0}; // the graph and its executable graphs
  KeptLink *kept{nullptr};
};

struct ExecLink {
  cudaGraphExec_t exec;
  CaptureRecord *record;
  ExecLink *next;
};

} // namespace

static constexpr int maxTrackedDevices{64};

// Protects the lists below. Also held during the calls that a capture does not
// allow, so that no capture begins meanwhile.
static Lock captureLock;
// The lock is not recursive.
static thread_local bool holdsCaptureLock{false};
// Held while a thread waits for a device, so that no capture begins on the
// device during the wait. Taken before captureLock.
static Lock deviceWaitLock[maxTrackedDevices];
static std::atomic<int> activeCaptures{0};
static CaptureRecord *capturing{nullptr};
static CaptureRecord *graphs{nullptr};
static ExecLink *execs{nullptr};
static KeptBlock *ready{nullptr}; // blocks without holder, not freed yet
static std::atomic<int> readyBlocks{0};

// Set when this thread skipped a cleanup synchronize: a free that is not
// deferred has to synchronize by itself.
static thread_local bool owesSynchronize{false};

namespace {
class CaptureCriticalSection {
public:
  CaptureCriticalSection() {
    captureLock.Take();
    holdsCaptureLock = true;
  }
  ~CaptureCriticalSection() {
    holdsCaptureLock = false;
    captureLock.Drop();
  }
};
} // namespace

template <typename T, typename... X> static T *newNode(X &&...x) {
  Terminator terminator{__FILE__, __LINE__};
  return New<T>{terminator}(std::forward<X>(x)...).release();
}

// The current device of the calling thread, negative if not known.
static int currentDevice() {
  int device{-1};
  if (cudaGetDevice(&device) != cudaSuccess || device >= maxTrackedDevices) {
    device = -1;
  }
  return device;
}

// The device of \p stream, negative if not known.
static int deviceOfStream(cudaStream_t stream) {
#if CUDART_VERSION >= 12080
  // A stream can be captured while another device is the current one.
  cudaError_t priorErr{cudaPeekAtLastError()};
  int device{-1};
  if (cudaStreamGetDevice(stream, &device) == cudaSuccess) {
    return device < maxTrackedDevices ? device : -1;
  }
  // The driver may be older than the call.
  if (priorErr == cudaSuccess) {
    (void)cudaGetLastError();
  }
#endif
  // Taken to be the current device.
  return currentDevice();
}

static Lock &waitLockOf(int device) {
  return deviceWaitLock[device < 0 ? 0 : device];
}

static CaptureRecord *unlinkCapture(cudaStream_t stream) {
  for (CaptureRecord **link{&capturing}; *link; link = &(*link)->next) {
    if ((*link)->stream == stream) {
      CaptureRecord *record{*link};
      *link = record->next;
      --activeCaptures;
      return record;
    }
  }
  return nullptr;
}

// Frees \p record. Its blocks lose one holder, and are kept forever unless
// \p releaseBlocks.
static void destroyRecord(CaptureRecord *record, bool releaseBlocks) {
  // Without the device there is no way to wait for the kernels.
  releaseBlocks &= record->device >= 0;
  while (auto *link{record->kept}) {
    record->kept = link->next;
    KeptBlock *block{link->block};
    block->forever |= !releaseBlocks;
    if (--block->holders == 0) {
      if (block->forever) {
        FreeMemory(block);
      } else {
        block->nextReady = ready;
        ready = block;
        ++readyBlocks;
      }
    }
    FreeMemory(link);
  }
  FreeMemory(record);
}

static void dropGraphUser(CaptureRecord *record) {
  if (--record->users != 0) {
    return;
  }
  for (CaptureRecord **link{&graphs}; *link; link = &(*link)->next) {
    if (*link == record) {
      *link = record->next;
      break;
    }
  }
  destroyRecord(record, /*releaseBlocks=*/true);
}

// Forgets the captures that were ended without CUFStreamEndCapture. Their
// graphs are not known, so their blocks are kept forever. Returns true if a
// capture is still in progress.
static bool captureInProgress() {
  for (CaptureRecord **link{&capturing}; *link;) {
    CaptureRecord *record{*link};
    cudaError_t priorErr{cudaPeekAtLastError()};
    cudaStreamCaptureStatus status{cudaStreamCaptureStatusActive};
    if (cudaStreamIsCapturing(record->stream, &status) == cudaSuccess &&
        status == cudaStreamCaptureStatusNone) {
      *link = record->next;
      --activeCaptures;
      destroyRecord(record, /*releaseBlocks=*/false);
    } else {
      link = &record->next;
    }
    if (priorErr == cudaSuccess && cudaPeekAtLastError() != cudaSuccess) {
      (void)cudaGetLastError();
    }
  }
  return capturing != nullptr;
}

// True if one of the captures in progress may be on \p device: no thread may
// wait for that device.
static bool capturingOnDevice(int device) {
  for (CaptureRecord *record{capturing}; record; record = record->next) {
    if (device < 0 || record->device < 0 || record->device == device) {
      return true;
    }
  }
  return false;
}

// Frees the blocks without holder that only the current device may still
// read. A launch of a destroyed graph may still run, so the device is
// synchronized first. No capture allows the free.
static void freeReadyBlocks() {
  if (!ready) {
    return;
  }
  int device{currentDevice()};
  if (device < 0 || captureInProgress()) {
    return;
  }
  std::uint64_t deviceBit{std::uint64_t{1} << device};
  bool waited{false};
  // The blocks are left allocated if the device cannot be used anymore.
  bool deviceIsActive{false};
  for (KeptBlock **link{&ready}; *link;) {
    KeptBlock *block{*link};
    if (block->devices & deviceBit) {
      if (!waited) {
        waited = true;
        deviceIsActive = RTNAME(CUFDeviceIsActive)() &&
            cudaDeviceSynchronize() == cudaSuccess;
      }
      block->devices &= ~deviceBit;
    }
    if (block->devices == 0) {
      *link = block->nextReady;
      --readyBlocks;
      if (deviceIsActive) {
        block->freeFn(block->ptr);
      }
      FreeMemory(block);
    } else {
      link = &block->nextReady;
    }
  }
}

bool CUFFreeOrKeepForCapturedGraphs(void *ptr, void (*freeFn)(void *)) {
  // Held during the free: no capture begins meanwhile.
  CaptureCriticalSection critical;
  bool inCapture{activeCaptures.load() != 0 && captureInProgress()};
  if (owesSynchronize && !capturingOnDevice(currentDevice())) {
    // The capture that kept this thread from waiting has ended.
    owesSynchronize = false;
    (void)cudaDeviceSynchronize();
  }
  if (!inCapture) {
    freeFn(ptr);
    // Their graphs may have been destroyed while another device was current.
    freeReadyBlocks();
    return false;
  }
  if (ptr) {
    // The launch may be in any of the captures in progress.
    KeptBlock *block{newNode<KeptBlock>(ptr, freeFn)};
    for (CaptureRecord *record{capturing}; record; record = record->next) {
      record->kept = newNode<KeptLink>(block, record->kept);
      ++block->holders;
      if (record->device >= 0) {
        block->devices |= std::uint64_t{1} << record->device;
      }
    }
  }
  return true;
}

int CUFStreamDestroyAndEndCapture(cudaStream_t stream) {
  // Held across the call: the stream cannot be asked for its capture anymore.
  CaptureCriticalSection critical;
  cudaError_t err{cudaStreamDestroy(stream)};
  if (err == cudaSuccess) {
    if (auto *record{unlinkCapture(stream)}) {
      destroyRecord(record, /*releaseBlocks=*/true);
    }
    freeReadyBlocks();
  }
  return err;
}

RelaxedStreamCaptureScope::RelaxedStreamCaptureScope()
    : locked_{!holdsCaptureLock} {
  if (locked_) {
    captureLock.Take();
    holdsCaptureLock = true;
  }
  // No CUDA call unless a capture is in progress: the call would make the CUDA
  // runtime pick a device before the program or its runtime has chosen one.
  exchanged_ = activeCaptures.load() != 0 &&
      cudaThreadExchangeStreamCaptureMode(&mode_) == cudaSuccess;
}

RelaxedStreamCaptureScope::~RelaxedStreamCaptureScope() {
  if (exchanged_) {
    (void)cudaThreadExchangeStreamCaptureMode(&mode_);
  }
  if (locked_) {
    holdsCaptureLock = false;
    captureLock.Drop();
  }
}

extern "C" {
RT_EXT_API_GROUP_BEGIN

void RTDEF(CUFCleanupSynchronize)() {
  int device{currentDevice()};
  CriticalSection wait{waitLockOf(device)};
  if (activeCaptures.load() != 0) {
    CaptureCriticalSection critical;
    if (captureInProgress() && capturingOnDevice(device)) {
      owesSynchronize = true;
      return;
    }
  }
  owesSynchronize = false;
  (void)cudaDeviceSynchronize();
  if (readyBlocks.load() != 0) {
    // Their graphs may have been destroyed while another device was current.
    CaptureCriticalSection critical;
    freeReadyBlocks();
  }
}

int RTDEF(CUFStreamBeginCapture)(cudaStream_t stream, int mode) {
  int device{deviceOfStream(stream)};
  CriticalSection wait{waitLockOf(device)};
  CaptureCriticalSection critical;
  cudaError_t err{
      cudaStreamBeginCapture(stream, static_cast<cudaStreamCaptureMode>(mode))};
  if (err == cudaSuccess) {
    // A capture of this stream that was not ended here: its graph is not
    // known, so its blocks are never freed.
    if (auto *stale{unlinkCapture(stream)}) {
      destroyRecord(stale, /*releaseBlocks=*/false);
    }
    capturing = newNode<CaptureRecord>(stream, device, capturing);
    ++activeCaptures;
  }
  return err;
}

int RTDEF(CUFStreamEndCapture)(cudaStream_t stream, cudaGraph_t *graph) {
  // Held across the call, or another thread would take the capture for one
  // that was ended without this wrapper.
  CaptureCriticalSection critical;
  cudaError_t err{cudaStreamEndCapture(stream, graph)};
  bool ended{err == cudaSuccess};
  if (!ended && capturing) {
    // The capture goes on after some errors, e.g. when ended on a thread that
    // is not allowed to end it.
    cudaStreamCaptureStatus status{cudaStreamCaptureStatusActive};
    ended = cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
        status == cudaStreamCaptureStatusNone;
  }
  if (auto *record{ended ? unlinkCapture(stream) : nullptr}) {
    if (err == cudaSuccess && graph && *graph) {
      record->graph = *graph;
      record->users = 1;
      record->next = graphs;
      graphs = record;
    } else {
      destroyRecord(record, /*releaseBlocks=*/true);
    }
  }
  freeReadyBlocks();
  return err;
}

int RTDEF(CUFGraphInstantiate)(
    cudaGraphExec_t *exec, cudaGraph_t graph, unsigned long long flags) {
  cudaError_t err{cudaGraphInstantiate(exec, graph, flags)};
  if (err == cudaSuccess && graph) {
    CaptureCriticalSection critical;
    for (CaptureRecord *record{graphs}; record; record = record->next) {
      if (record->graph == graph) {
        // The executable graph can be launched after the graph is destroyed.
        execs = newNode<ExecLink>(*exec, record, execs);
        ++record->users;
        break;
      }
    }
  }
  return err;
}

int RTDEF(CUFGraphExecDestroy)(cudaGraphExec_t exec) {
  CaptureCriticalSection critical;
  cudaError_t err{cudaGraphExecDestroy(exec)};
  if (err == cudaSuccess) {
    for (ExecLink **link{&execs}; *link; link = &(*link)->next) {
      if ((*link)->exec == exec) {
        ExecLink *found{*link};
        *link = found->next;
        dropGraphUser(found->record);
        FreeMemory(found);
        break;
      }
    }
  }
  freeReadyBlocks();
  return err;
}

int RTDEF(CUFGraphDestroy)(cudaGraph_t graph) {
  CaptureCriticalSection critical;
  cudaError_t err{cudaGraphDestroy(graph)};
  if (err == cudaSuccess && graph) {
    for (CaptureRecord *record{graphs}; record; record = record->next) {
      if (record->graph == graph) {
        record->graph = nullptr;
        dropGraphUser(record);
        break;
      }
    }
  }
  freeReadyBlocks();
  return err;
}

RT_EXT_API_GROUP_END
}

} // namespace Fortran::runtime::cuda
