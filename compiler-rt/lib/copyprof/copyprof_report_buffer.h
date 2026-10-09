//===-- copyprof_report_buffer.h --------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// This file declares the report buffer, a fixed-size bump allocator in which
/// threads store their CopyProf reports until they are flushed.
///
//===----------------------------------------------------------------------===//

#ifndef COPYPROF_REPORT_BUFFER_H_
#define COPYPROF_REPORT_BUFFER_H_

#include "sanitizer_common/sanitizer_internal_defs.h"

namespace __copyprof {

// A fixed-size buffer offering a simple bump-allocation mechanism.
// Used to store `CopyProfReport`s. Thread-compatible.
class ReportBuffer final {
 public:
  // Constructs a `ReportBuffer` managing `buffer_size` bytes of payload storage
  // immediately following `*this` in memory.
  explicit ReportBuffer(usize buffer_size);
  ReportBuffer(const ReportBuffer&) = delete;
  ReportBuffer& operator=(const ReportBuffer&) = delete;

  // Allocates `num_bytes` bytes from the buffer and returns a pointer to the
  // start of the allocation, or `nullptr` if `num_bytes` exceeds the buffer's
  // remaining capacity.
  void* TryAllocate(usize num_bytes);

  // Resets the allocation offset to zero so the buffer can be reused.
  void Reset();

  // Returns a pointer to the start of the usable payload storage immediately
  // following this `ReportBuffer` header.
  char* data();
  const char* data() const;

  // Current offset (in bytes) into the report buffer, i.e., the number of
  // bytes that have been allocated so far.
  usize pos() const;

  // `ReportBuffer` instances are part of an `IntrusiveList` so need a `next`
  // pointer.
  ReportBuffer* next = nullptr;

 private:
  const usize buffer_size_;
  usize pos_ = 0;
};

}  // namespace __copyprof

#endif  // COPYPROF_REPORT_BUFFER_H_
