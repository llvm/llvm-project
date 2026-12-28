//===- QueueManager.cpp -----------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "QueueManager.h"
#include "AccPrint.h"
#include "Debug.h"
#include "openacc.h"
#include "llvm/ADT/STLExtras.h"
#include <mutex>

namespace llvm::acc::target::icv {
/// The value of acc-default-async-var that every thread starts with (OpenACC
/// 3.4, sec. 2.3.1: implementation-defined).
static constexpr int64_t InitialDefaultAsync = 0;

/// OpenACC 3.4, sec. 2.3 "Internal Control Variables"
/// "acc-default-async-var - controls which asynchronous queue is used when none
/// appears in an async clause."
static thread_local int64_t AccDefaultAsyncVar = InitialDefaultAsync;
} // namespace llvm::acc::target::icv

namespace llvm::acc::target {
QueueManagerTy *QM = nullptr;
} // namespace llvm::acc::target

using namespace llvm::acc::target;

/// Warn once that asynchronous execution runs synchronously.
static void warnSync() {
  static std::once_flag Warned;
  std::call_once(Warned, [] {
    REPORT_WARN() << "Asynchronous execution is not supported yet, "
                     "operations with an async clause or argument run "
                     "synchronously";
  });
}

/// Resolves \p Async through acc_async_noval and acc_async_default to
/// acc_async_sync or a non-negative queue number.
static int64_t resolve(int64_t Async) {
  if (Async == acc_async_noval || Async == acc_async_default)
    return icv::AccDefaultAsyncVar;
  if (Async < 0 && Async != acc_async_sync)
    REPORT_FATAL() << "Invalid async argument "
                   << llvm::acc::print::async(Async);
  return Async;
}

void QueueManagerTy::init() {}

void QueueManagerTy::deinit() {}

int64_t QueueManagerTy::getDefaultAsync() { return icv::AccDefaultAsyncVar; }

void QueueManagerTy::setDefaultAsync(int64_t Async) {
  if (Async == acc_async_default)
    Async = icv::InitialDefaultAsync;
  else if (Async == acc_async_noval || (Async < 0 && Async != acc_async_sync))
    REPORT_FATAL() << "Invalid default async argument "
                   << llvm::acc::print::async(Async);
  icv::AccDefaultAsyncVar = Async;
}

QueueManagerTy::QueueWrapperTy QueueManagerTy::getQueue(DeviceTy &Device,
                                                        int64_t Async) {
  if (resolve(Async) != acc_async_sync)
    warnSync();
  return QueueWrapperTy(Device);
}

// We always execute synchronously for now, so there is never anything to wait
// for.

void QueueManagerTy::wait(DeviceTy &Device, int64_t WaitArg) {
  resolve(WaitArg);
}

void QueueManagerTy::waitAsync(DeviceTy &Device, int64_t WaitArg,
                               int64_t Async) {
  resolve(WaitArg);
  resolve(Async);
}

void QueueManagerTy::waitAll(DeviceTy &Device) {}

void QueueManagerTy::waitAllAsync(DeviceTy &Device, int64_t Async) {
  resolve(Async);
}

int QueueManagerTy::waitAny(DeviceTy &Device,
                            llvm::ArrayRef<int64_t> WaitArgs) {
  // OpenACC 3.4, sec. 3.2.12: returns an index i associated with a wait_arg[i]
  // that is not acc_async_sync and meets the conditions that would evaluate
  // acc_async_test_device(wait_arg[i], dev_num) to true. If all the elements in
  // wait_arg are equal to acc_async_sync or count is equal to 0, these routines
  // return -1.
  for (auto [I, WaitArg] : llvm::enumerate(WaitArgs)) {
    int64_t TheQueue = resolve(WaitArg);
    if (TheQueue != acc_async_sync)
      return I;
  }
  return -1;
}

bool QueueManagerTy::test(DeviceTy &Device, int64_t WaitArg) {
  resolve(WaitArg);
  return true;
}

bool QueueManagerTy::testAll(DeviceTy &Device) { return true; }
