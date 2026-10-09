//===-- copyprof_stderr_backend.h -------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// This file declares the stderr reporting backend interface, formatting and
/// printing CopyProf reports to stderr.
///
//===----------------------------------------------------------------------===//

#ifndef COPYPROF_STDERR_BACKEND_H_
#define COPYPROF_STDERR_BACKEND_H_

#include "copyprof_report_backend.h"
#include "copyprof_report_buffer.h"

namespace __copyprof {

// Writes CopyProf reports to stderr.
class StderrBackend final : public ReportBackend {
 protected:
  ~StderrBackend() = default;

 public:
  static StderrBackend* Create();
  void Flush(const ReportBuffer* buffer) override;
  void Finalize() override;
};

}  // namespace __copyprof

#endif  // COPYPROF_STDERR_BACKEND_H_
