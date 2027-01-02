//===-- sanitizer_mac_crashreport.h --------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Publishes a structured summary of the current sanitizer report in the global
// `darwin_sanitizer_report`, where the Darwin crash reporter can find it
// in a crashing process. The payload is filled in by a
// DarwinCrashReportReceiver as the report is emitted.
//
// FIXME: the field widths below (other than the limits above) are a guess at
// the layout the crash reporter reads; confirm them against it.
//
//===----------------------------------------------------------------------===//
#ifndef SANITIZER_MAC_CRASHREPORT_H
#define SANITIZER_MAC_CRASHREPORT_H

#include "sanitizer_platform.h"

#if SANITIZER_APPLE

#  include <stdint.h>

#  include "sanitizer_common.h"
#  include "sanitizer_report_receiver.h"
#  include "sanitizer_stacktrace.h"

#  define DARWIN_SANITIZER_V1_CATEGORY_MAXLEN 32
#  define DARWIN_SANITIZER_V1_TYPE_MAXLEN 32
#  define DARWIN_SANITIZER_V1_STACK_DESCRIPTION_MAXLEN 128
#  define DARWIN_SANITIZER_V1_MAXSTACKS 4
#  define DARWIN_SANITIZER_V1_FRAMES_PER_STACK 64

// Values of darwin_sanitizer_report_payload_stack_v1::type.
#  define DARWIN_SANITIZER_V1_STACK_TYPE_OTHER 0
#  define DARWIN_SANITIZER_V1_STACK_TYPE_ALLOCATION 1
#  define DARWIN_SANITIZER_V1_STACK_TYPE_DEALLOCATION 2

struct darwin_sanitizer_report_stack_v1 {
  int32_t thread_id;
  uint64_t time;
  uint32_t num_frames;
  // Top-of-stack last.
  uintptr_t frames[DARWIN_SANITIZER_V1_FRAMES_PER_STACK];
};

struct darwin_sanitizer_report_payload_stack_v1 {
  uint16_t type;
  darwin_sanitizer_report_stack_v1 stack;
  char description[DARWIN_SANITIZER_V1_STACK_DESCRIPTION_MAXLEN];
};

struct darwin_sanitizer_report_payload_v1 {
  char category[DARWIN_SANITIZER_V1_CATEGORY_MAXLEN];
  char type[DARWIN_SANITIZER_V1_TYPE_MAXLEN];
  uintptr_t fault_address;
  uintptr_t allocation_address;
  uintptr_t allocation_size;
  uint32_t nstacks;
  darwin_sanitizer_report_payload_stack_v1
      stacks[DARWIN_SANITIZER_V1_MAXSTACKS];
};

struct darwin_sanitizer_report_payload {
  uint32_t vers;
  darwin_sanitizer_report_payload_v1 v1;
};

extern darwin_sanitizer_report_payload darwin_sanitizer_report;

namespace __sanitizer {

// Collects the events of each report and publishes them in
// darwin_sanitizer_report when the report finishes.
class DarwinCrashReportReceiver final : public ReportReceiver {
 public:
  void OnStart(const char* sanitizer, const char* type) override;
  void OnAddress(uptr addr, uptr size, ReportAddressKind kind) override;
  void OnStack(const StackTrace& stack, ReportStackKind kind,
               const char* desc) override;
  void OnFinish() override;

 private:
  darwin_sanitizer_report_payload report_ = {};
};

}  // namespace __sanitizer

#endif  // SANITIZER_APPLE

#endif  // SANITIZER_MAC_CRASHREPORT_H
