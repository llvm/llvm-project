//===-- sanitizer_report_receiver.cpp -------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "sanitizer_report_receiver.h"

#include "sanitizer_common.h"
#include "sanitizer_stacktrace.h"

namespace __sanitizer {

// Single receiver for now; registration happens once at init.
static ReportReceiver* g_receiver = nullptr;

void RegisterReportReceiver(ReportReceiver* r) {
  if (!r)
    return;
  CHECK(!g_receiver && "only one ReportReceiver is supported");
  g_receiver = r;
}

ReportReceiver* ReportReceiverTestOnlyReset(ReportReceiver* receiver) {
  ReportReceiver* prev = g_receiver;
  g_receiver = receiver;
  return prev;
}

ReportNotifier::ReportNotifier(const char* sanitizer, const char* type)
    : receiver_(g_receiver) {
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
                                 const char* desc, ThreadID os_tid) {
  if (!stack.trace || !stack.size)
    return;
  if (receiver_)
    receiver_->OnStack(stack, kind, os_tid, desc);
}

}  // namespace __sanitizer
