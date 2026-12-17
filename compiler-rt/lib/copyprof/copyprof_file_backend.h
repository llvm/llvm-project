//===-- copyprof_file_backend.h ---------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// This file declares the binary file reporting backend interface, enabling
/// CopyProf reports to be saved to disk for offline analysis and tooling.
///
//===----------------------------------------------------------------------===//

#ifndef COPYPROF_FILE_BACKEND_H_
#define COPYPROF_FILE_BACKEND_H_

#include "copyprof_report_backend.h"
#include "copyprof_report_buffer.h"
#include "sanitizer_common/sanitizer_dense_map.h"
#include "sanitizer_common/sanitizer_internal_defs.h"

namespace __copyprof {

// Writes report buffers to a raw binary CopyProf profile file.
//
// `Flush` and `Finalize` must not be called concurrently; `ReportSink`
// serializes `Flush` on its background thread and calls `Finalize` only after
// joining that thread.
//
// After a `fork()` without `exec()`, the child closes the inherited descriptor
// and drops subsequent reports instead of overwriting the parent's profile or
// opening a new file. Note that `fork()` after `ReportSink` has started its
// background thread is not yet safe, as `ReportSink` has no `atfork` handling.
class FileBackend final : public ReportBackend {
 protected:
  ~FileBackend() = default;

 public:
  FileBackend(const FileBackend&) = delete;
  FileBackend& operator=(const FileBackend&) = delete;
  FileBackend(FileBackend&&) = delete;
  FileBackend& operator=(FileBackend&&) = delete;

  // Opens `<path>.<pid>.<timestamp>.copyprof` and writes a placeholder header.
  // Returns `nullptr` (after reporting an error for open/write failures) if
  // `path` is null/empty or the file cannot be created. The caller owns the
  // returned instance and must either transfer it to `EnableBackgroundFlushing`
  // or call `Finalize()` and `InternalFree`.
  static FileBackend* Create(const char* path);
  void Flush(const ReportBuffer* buffer) override;
  void Finalize() override;

 private:
  FileBackend(fd_t report_fd, uptr owner_pid, char* profile_path);

  fd_t report_fd_;
  uptr owner_pid_;
  char* profile_path_;
  u64 num_reports_ = 0;
  // Stack trace IDs referenced by flushed reports. Released in `Finalize()`
  // because `ReportSink` frees backends via `InternalFree` without running
  // their destructor.
  DenseMap<u32, bool> seen_stack_ids_;
};

}  // namespace __copyprof

#endif  // COPYPROF_FILE_BACKEND_H_
