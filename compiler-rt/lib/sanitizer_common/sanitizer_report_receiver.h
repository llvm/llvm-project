//===-- sanitizer_report_receiver.h ------------------------------*- C++-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Incremental reporting API: sanitizers push structured events (addresses,
// stacks) to a registered ReportReceiver while a report is emitted.
//
//===----------------------------------------------------------------------===//
#ifndef SANITIZER_REPORT_RECEIVER_H
#define SANITIZER_REPORT_RECEIVER_H

#include "sanitizer_internal_defs.h"

namespace __sanitizer {

struct StackTrace;

// Role of a stack within a report.
enum ReportStackKind {
  kReportStackOther = 0,
  kReportStackAllocation = 1,
  kReportStackDeallocation = 2,
};

// Role of an address passed to OnAddress.
enum ReportAddressKind {
  kReportAddressFault = 0,
  kReportAddressAllocation = 1,
};

// Observer of a report. Callbacks run in report-order between OnStart and
// OnFinish. Every pointer or reference argument (strings, the StackTrace and
// its frame array) is only valid for the duration of the call. Strings are
// NUL-terminated and `desc` may be null.
class ReportReceiver {
 public:
  // `type` is the short error name, e.g. "heap-use-after-free".
  virtual void OnStart(const char* sanitizer, const char* type) {}
  // A memory address involved in the report. `size` may be 0.
  virtual void OnAddress(uptr addr, uptr size, ReportAddressKind kind) {}
  // A backtrace involved in the report, ordered innermost-frame first
  // (trace[0] is top-of-stack).
  virtual void OnStack(const StackTrace& stack, ReportStackKind kind,
                       const char* desc) {}
  virtual void OnFinish() {}

 protected:
  // Receivers are never deleted through this interface.
  ~ReportReceiver() = default;
};

// Sets the active receiver (or nullptr to clear) and returns the previous one.
// Call during init (or in tests when no reports are in flight).
ReportReceiver* SetReportReceiver(ReportReceiver* receiver);

// Forwards events to the registered receiver, if any. Calls OnStart on
// construction and OnFinish on destruction. Callers must hold
// ScopedErrorReportLock; callbacks may run from a signal handler.
class ReportNotifier {
 public:
  ReportNotifier(const char* sanitizer, const char* type);
  ~ReportNotifier();

  explicit operator bool() const { return receiver_ != nullptr; }

  void NotifyAddress(uptr addr, uptr size, ReportAddressKind kind);

  // Frames must be ordered innermost-first. Empty stack is a no-op.
  void NotifyStack(const StackTrace& stack, ReportStackKind kind,
                   const char* desc);

 private:
  ReportReceiver* receiver_;

  ReportNotifier(const ReportNotifier&) = delete;
  void operator=(const ReportNotifier&) = delete;
};

}  // namespace __sanitizer

#endif  // SANITIZER_REPORT_RECEIVER_H
