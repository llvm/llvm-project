//===-- copyprof_report.h ---------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// This file declares the data structures used to represent copy profiling
/// reports.
///
//===----------------------------------------------------------------------===//

#ifndef COPYPROF_REPORT_H_
#define COPYPROF_REPORT_H_

#include "copyprof_report_buffer.h"
#include "sanitizer_common/sanitizer_internal_defs.h"

namespace __copyprof {

// Describes an unnecessary copy made by the user application.
struct CopyProfReport {
  // The ID of the stack trace pointing to the location where the unnecessary
  // copy was destroyed.
  u32 stack_trace_id;
  // The transitive size of the unnecessary copy in bytes (static size plus any
  // dynamic allocations made during the copy).
  usize copy_num_bytes;
};

// Each `ReportBuffer` header is followed immediately in memory by an array of
// `CopyProfReport`s. Ensure the payload starts at a `CopyProfReport`-aligned
// address so placement-new and typed reads of `CopyProfReport` never cause
// alignment UB.
static_assert(alignof(ReportBuffer) >= alignof(CopyProfReport));
static_assert(sizeof(ReportBuffer) % alignof(CopyProfReport) == 0);

}  // namespace __copyprof

#endif  // COPYPROF_REPORT_H_
