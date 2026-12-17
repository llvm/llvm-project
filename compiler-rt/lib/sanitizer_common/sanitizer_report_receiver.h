//===-- sanitizer_report_receiver.h ------------------------------*- C++-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Incremental reporting API: sanitizers push structured events (addresses,
// stacks, summary) to a registered ReportReceiver while a report is emitted.
// NotifyX methods only notify the receiver; the caller prints.
//
//===----------------------------------------------------------------------===//
#ifndef SANITIZER_REPORT_RECEIVER_H
#define SANITIZER_REPORT_RECEIVER_H

#include "sanitizer_internal_defs.h"

namespace __sanitizer {

struct StackTrace;

// Role of a stack within a report.
enum ReportStackKind {
  // Anything that is not an allocation, deallocation, or fault stack.
  kReportStackOther = 0,
  // Stack of the offending operation itself.
  kReportStackFault = 1,
  kReportStackAllocation = 2,
  kReportStackDeallocation = 3,
};

// Order of the frames in a StackTrace, which differs between sanitizers.
enum ReportStackOrder {
  // trace[0] is the innermost (top-of-stack) frame (e.g. ASan).
  kReportStackTopFirst = 0,
  // trace[0] is the outermost frame (e.g. TSan).
  kReportStackBottomFirst = 1,
};

// Optional role hint for OnAddress. Receivers may use this to tell a fault
// address apart from an associated heap allocation.
enum ReportAddressKind {
  kReportAddressOther = 0,
  kReportAddressFault = 1,
  kReportAddressAllocation = 2,
};

// Observer of a report. Callbacks run in order between OnStart and OnFinish;
// pointers are valid only during the call. Strings are NUL-terminated and
// `desc` may be null.
class ReportReceiver {
 public:
  // `type` is the short error name, e.g. "heap-use-after-free".
  virtual void OnStart(const char* sanitizer, const char* type) {}
  // A memory address involved in the report. `size` may be 0.
  virtual void OnAddress(uptr addr, uptr size, ReportAddressKind kind,
                         const char* desc) {}
  // A backtrace involved in the report, with frames in `order`. `os_tid` is
  // the OS ThreadID (0 if unknown), resolved by each sanitizer under its own
  // locking rules.
  virtual void OnStack(const StackTrace& stack, ReportStackOrder order,
                       ReportStackKind kind, ThreadID os_tid,
                       const char* desc) {}
  // Formatted "SUMMARY: <sanitizer>: ..." line, if summary printing is enabled.
  virtual void OnSummary(const char* summary) {}
  virtual void OnFinish() {}

 protected:
  // Receivers are never deleted through this interface.
  ~ReportReceiver() = default;
};

// Register the (single) receiver; it must outlive the process. Registering a
// second one is fatal. Not thread-safe; call during init.
void RegisterReportReceiver(ReportReceiver* receiver);
// Replaces the registered receiver for testing and returns the previous one.
ReportReceiver* ReportReceiverTestOnlyReset(ReportReceiver* receiver = nullptr);

// Forwards events to the registered receiver, if any. Lives for one report.
class ScopedSanitizerReport {
 public:
  ScopedSanitizerReport(const char* sanitizer, const char* type);
  ~ScopedSanitizerReport();

  // Returns the active report for the current thread under
  // ScopedErrorReportLock, or nullptr if none is active.
  static ScopedSanitizerReport* Current();

  // Notify OnAddress. Does not print.
  void NotifyAddress(uptr addr, uptr size, ReportAddressKind kind,
                     const char* desc);

  // Notify OnStack. Does not print. Empty stack is treated as a no-op.
  void NotifyStack(const StackTrace& stack, ReportStackKind kind,
                   const char* desc, ThreadID os_tid,
                   ReportStackOrder order = kReportStackTopFirst);

 private:
  ScopedSanitizerReport(const ScopedSanitizerReport&) = delete;
  void operator=(const ScopedSanitizerReport&) = delete;
};

}  // namespace __sanitizer

#endif  // SANITIZER_REPORT_RECEIVER_H
