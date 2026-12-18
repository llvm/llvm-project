//===-- sanitizer_mac_crashreport.cpp -------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "sanitizer_platform.h"

#if SANITIZER_APPLE

#  include "sanitizer_common.h"
#  include "sanitizer_libc.h"
#  include "sanitizer_mac_crashreport.h"

darwin_sanitizer_report_payload darwin_sanitizer_report;

namespace __sanitizer {

void DarwinCrashReportReceiver::OnStart(const char* sanitizer,
                                        const char* type) {
  internal_memset(&report_, 0, sizeof(report_));
  report_.vers = 1;
  internal_strncpy(report_.v1.category, SanitizerToolName,
                   DARWIN_SANITIZER_V1_CATEGORY_MAXLEN);
  report_.v1.category[DARWIN_SANITIZER_V1_CATEGORY_MAXLEN - 1] = 0;
  internal_strncpy(report_.v1.type, type, DARWIN_SANITIZER_V1_TYPE_MAXLEN);
  report_.v1.type[DARWIN_SANITIZER_V1_TYPE_MAXLEN - 1] = 0;
}

void DarwinCrashReportReceiver::OnAddress(uptr addr, uptr size,
                                          ReportAddressKind kind) {
  if (kind == kReportAddressAllocation) {
    report_.v1.allocation_address = addr;
    report_.v1.allocation_size = size;
  } else {
    report_.v1.fault_address = addr;
  }
}

void DarwinCrashReportReceiver::OnStack(const StackTrace& stack,
                                        ReportStackKind kind,
                                        const char* desc) {
  if (report_.v1.nstacks >= DARWIN_SANITIZER_V1_MAXSTACKS)
    return;
  darwin_sanitizer_report_payload_stack_v1& res =
      report_.v1.stacks[report_.v1.nstacks++];
  switch (kind) {
    case kReportStackAllocation:
      res.type = DARWIN_SANITIZER_V1_STACK_TYPE_ALLOCATION;
      break;
    case kReportStackDeallocation:
      res.type = DARWIN_SANITIZER_V1_STACK_TYPE_DEALLOCATION;
      break;
    case kReportStackOther:
      res.type = DARWIN_SANITIZER_V1_STACK_TYPE_OTHER;
      break;
  }
  // Stacks are not attributed to a thread.
  res.stack.thread_id = -1;
  res.stack.time = 0;

  // Clamp to the payload capacity, keeping the top frames.
  res.stack.num_frames =
      Min((uptr)stack.size, (uptr)DARWIN_SANITIZER_V1_FRAMES_PER_STACK);
  // ReportReceiver stacks are top-of-stack-first; the payload stores them
  // top-of-stack-last.
  for (uptr i = 0; i < res.stack.num_frames; i++)
    res.stack.frames[i] = stack.trace[res.stack.num_frames - i - 1];

  internal_strncpy(res.description, desc ? desc : "",
                   DARWIN_SANITIZER_V1_STACK_DESCRIPTION_MAXLEN);
  res.description[DARWIN_SANITIZER_V1_STACK_DESCRIPTION_MAXLEN - 1] = 0;
}

void DarwinCrashReportReceiver::OnFinish() {
  darwin_sanitizer_report = report_;
}

}  // namespace __sanitizer

#endif  // SANITIZER_APPLE
