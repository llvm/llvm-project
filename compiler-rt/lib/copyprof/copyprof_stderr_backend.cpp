//===-- copyprof_stderr_backend.cpp ---------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// This file implements the stderr reporting backend for CopyProf, formatting
/// and printing copy profiling reports to stderr.
///
//===----------------------------------------------------------------------===//

#include "copyprof_stderr_backend.h"

#include "copyprof_report.h"
#include "sanitizer_common/sanitizer_allocator_internal.h"
#include "sanitizer_common/sanitizer_common.h"
#include "sanitizer_common/sanitizer_placement_new.h"
#include "sanitizer_common/sanitizer_stackdepot.h"

namespace __copyprof {

StderrBackend* StderrBackend::Create() {
  return new (InternalAlloc(sizeof(StderrBackend))) StderrBackend();
}

void StderrBackend::Flush(const ReportBuffer* buffer) {
  const char* data = buffer->data();
  usize pos = buffer->pos();
  InternalScopedString output;
  for (usize offset = 0; offset + sizeof(CopyProfReport) <= pos;
       offset += sizeof(CopyProfReport)) {
    output.clear();
    const auto* report = reinterpret_cast<const CopyProfReport*>(data + offset);
    output.AppendF(
        "[copyprof] Destroyed unnecessary copy amounting to %zu bytes:\n",
        report->copy_num_bytes);
    StackTrace trace = StackDepotGet(report->stack_trace_id);
    trace.PrintTo(&output);
    Printf("%s", output.data());
  }
}

void StderrBackend::Finalize() {}

}  // namespace __copyprof
