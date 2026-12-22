//===- QueueManager.h -------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Async queue management of the OpenACC runtime.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_ACC_OFFLOAD_QUEUE_MANAGER_H_
#define LLVM_ACC_OFFLOAD_QUEUE_MANAGER_H_

#include "Shared/Debug.h"
#include "omptarget.h"
#include "llvm/ADT/ArrayRef.h"
#include <cstdint>

namespace llvm::acc::target {

class QueueManagerTy {
public:
  /// Wraps the AsyncInfoTy associated with a queue. This can be both
  /// asynchronous or synchronous if the requested queue is acc_async_sync.
  /// NOTE Asynchronous execution is not supported yet.
  class QueueWrapperTy {
    AsyncInfoTy AsyncInfo;

  public:
    explicit QueueWrapperTy(DeviceTy &Device) : AsyncInfo(Device) {}
    QueueWrapperTy(const QueueWrapperTy &) = delete;
    QueueWrapperTy &operator=(const QueueWrapperTy &) = delete;

    AsyncInfoTy &getAsyncInfo() { return AsyncInfo; }
  };

  void init();
  void deinit();

  /// acc_get_default_async: the acc-default-async-var of the calling thread.
  int64_t getDefaultAsync();
  /// acc_set_default_async, and the default_async clause of the set directive.
  /// acc_async_default resets the calling thread to the initial value.
  void setDefaultAsync(int64_t Async);

  /// The queue of \p Async on \p Device.
  QueueWrapperTy getQueue(DeviceTy &Device, int64_t Async);

  /// Wait until the queue of \p WaitArg on \p Device is empty.
  void wait(DeviceTy &Device, int64_t WaitArg);
  /// Make the queue of \p Async wait for the queue of \p WaitArg.
  void waitAsync(DeviceTy &Device, int64_t WaitArg, int64_t Async);
  /// Wait until all queues on \p Device are empty.
  void waitAll(DeviceTy &Device);
  /// Make the queue of \p Async wait for all other queues on \p Device.
  void waitAllAsync(DeviceTy &Device, int64_t Async);
  /// Wait until one of the queues of \p WaitArgs is empty and return its
  /// index, or -1 if they are all acc_async_sync.
  int waitAny(DeviceTy &Device, llvm::ArrayRef<int64_t> WaitArgs);
  /// Whether the queue of \p WaitArg on \p Device is empty.
  bool test(DeviceTy &Device, int64_t WaitArg);
  /// Whether all queues on \p Device are empty.
  bool testAll(DeviceTy &Device);
};

extern QueueManagerTy *QM;

inline QueueManagerTy &getQM() {
  if (!QM)
    REPORT_FATAL() << "The OpenACC queue manager was uninitialized.";
  return *QM;
}
} // namespace llvm::acc::target

#endif // LLVM_ACC_OFFLOAD_QUEUE_MANAGER_H_
