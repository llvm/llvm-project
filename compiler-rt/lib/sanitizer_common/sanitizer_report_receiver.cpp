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
static ScopedSanitizerReport* g_active_report = nullptr;

static void ForwardSummary(const char* summary) {
  if (g_receiver)
    g_receiver->OnSummary(summary);
}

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

ScopedSanitizerReport::ScopedSanitizerReport(const char* sanitizer,
                                             const char* type) {
  // Reports are serialized by the error report lock; receivers rely on it.
  ScopedErrorReportLock::CheckLocked();
  CHECK(!g_active_report);
  g_active_report = this;
  if (g_receiver) {
    g_receiver->OnStart(sanitizer, type);
    SetReportSummaryCallback(ForwardSummary);
  }
}

ScopedSanitizerReport::~ScopedSanitizerReport() {
  if (g_receiver) {
    SetReportSummaryCallback(nullptr);
    g_receiver->OnFinish();
  }
  g_active_report = nullptr;
}

ScopedSanitizerReport* ScopedSanitizerReport::Current() {
  return g_active_report;
}

void ScopedSanitizerReport::NotifyAddress(uptr addr, uptr size,
                                          ReportAddressKind kind,
                                          const char* desc) {
  // Do not filter addr == 0: callers omit the call when unknown, so 0x0
  // represents a genuine null-pointer dereference.
  if (g_receiver)
    g_receiver->OnAddress(addr, size, kind, desc);
}

void ScopedSanitizerReport::NotifyStack(const StackTrace& stack,
                                        ReportStackKind kind, const char* desc,
                                        ThreadID os_tid,
                                        ReportStackOrder order) {
  if (!stack.trace || !stack.size)
    return;
  if (g_receiver)
    g_receiver->OnStack(stack, order, kind, os_tid, desc);
}

}  // namespace __sanitizer
