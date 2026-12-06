//===-- copyprof_report_sink.h ----------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// This file declares the background report sink interface, coordinating
/// asynchronous report processing across reporting backends.
///
//===----------------------------------------------------------------------===//

#ifndef COPYPROF_REPORT_SINK_H_
#define COPYPROF_REPORT_SINK_H_

#include "copyprof_report_backend.h"
#include "copyprof_report_buffer.h"

namespace __copyprof {

// Acquires a `ReportBuffer` from the sink, or returns `nullptr` if background
// flushing is currently disabled. Thread-safe.
ReportBuffer* AcquireReportBuffer();
// Returns a `ReportBuffer` to the sink so it can be flushed asynchronously. If
// background flushing is disabled, the buffer's reports are dropped and the
// buffer is recycled for reuse. Does nothing if `buffer` is `nullptr`.
// Thread-safe.
void ReturnReportBuffer(ReportBuffer* buffer);

// Enables asynchronous flushing of reports to `backend`. Must be called on the
// main thread (not concurrent with `DisableBackgroundFlushing`), and must not
// be called while background flushing is already enabled.
// Takes ownership of `backend`.
void EnableBackgroundFlushing(ReportBackend* backend);

// Disables background flushing, flushes all buffers previously returned to the
// sink, invokes `Finalize()` on the backend, and frees it.
// Buffers still owned by live threads are not flushed and their reports will be
// lost. Afterwards, `AcquireReportBuffer` returns `nullptr` and returned
// buffers are recycled without flushing, so threads that keep running drop any
// further reports.
// Typically called on the main thread at program exit; not thread-safe with
// `EnableBackgroundFlushing` or concurrent calls to
// `DisableBackgroundFlushing`, but idempotent (calling when already disabled is
// a no-op).
void DisableBackgroundFlushing();

}  // namespace __copyprof

#endif  // COPYPROF_REPORT_SINK_H_
