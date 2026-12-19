//===-- copyprof_reporting.h ----------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// This file declares the reporting interface that is used to log unnecessary
// copies identified during object destruction.
///
//===----------------------------------------------------------------------===//

#ifndef COPYPROF_REPORTING_H_
#define COPYPROF_REPORTING_H_

#include "sanitizer_common/sanitizer_common.h"

namespace __copyprof {

// Logs a CopyProf report to an in-memory buffer for the current thread. `pc`
// and `bp` are the program counter and frame pointer where the copy was
// destroyed, `obj_size` its size in bytes (including memory allocated while
// copying it), and `did_allocate` whether the copy allocated memory. Reports
// are silently dropped while background flushing is disabled (e.g. during
// process exit).
void LogCopyProfReport(uptr pc, uptr bp, usize obj_size, bool did_allocate);

// Returns the calling thread's report buffer to the sink so it can be flushed.
// Intended to be called from the `atexit` handler right before disabling
// background flushing, since the thread executing `atexit` (typically the main
// thread) does not run thread-local destructors beforehand.
void ReturnCurrentThreadReportBuffer();

}  // namespace __copyprof

#endif  // COPYPROF_REPORTING_H_
