//===-- sanitizer_report_receiver.cpp -------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "sanitizer_report_receiver.h"

#include "sanitizer_atomic.h"
#include "sanitizer_common.h"
#include "sanitizer_stacktrace.h"

namespace __sanitizer {

static atomic_uintptr_t g_receiver;

ReportReceiver* SetReportReceiver(ReportReceiver* receiver) {
  uptr prev = atomic_load(&g_receiver, memory_order_acquire);
  while (!atomic_compare_exchange_weak(&g_receiver, &prev,
                                       reinterpret_cast<uptr>(receiver),
                                       memory_order_acq_rel)) {
  }
  return reinterpret_cast<ReportReceiver*>(prev);
}

ReportNotifier::ReportNotifier(const char* sanitizer, const char* type)
    : receiver_(reinterpret_cast<ReportReceiver*>(
          atomic_load(&g_receiver, memory_order_acquire))) {
  // Reports are serialized by the error report lock; receivers rely on it.
  ScopedErrorReportLock::CheckLocked();
  if (receiver_)
    receiver_->OnStart(sanitizer, type);
}

ReportNotifier::~ReportNotifier() {
  if (receiver_)
    receiver_->OnFinish();
}

void ReportNotifier::NotifyAddress(uptr addr, uptr size,
                                   ReportAddressKind kind) {
  // Do not filter addr == 0: callers omit the call when unknown, so 0x0
  // represents a genuine null-pointer dereference.
  if (receiver_)
    receiver_->OnAddress(addr, size, kind);
}

void ReportNotifier::NotifyStack(const StackTrace& stack, ReportStackKind kind,
                                 const char* desc) {
  if (!stack.trace || !stack.size)
    return;
  if (receiver_)
    receiver_->OnStack(stack, kind, desc);
}

}  // namespace __sanitizer
