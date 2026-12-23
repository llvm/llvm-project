//===-- copyprof_stack.cpp ----------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// This file implements stack unwinding utilities for CopyProf, enabling
/// stack trace collection for copy profiling reports.
///
//===----------------------------------------------------------------------===//

#include "copyprof_internal.h"
#include "sanitizer_common/sanitizer_common.h"
#include "sanitizer_common/sanitizer_stacktrace.h"

namespace __sanitizer {
namespace {

struct ThreadStackBounds {
  uptr top;
  uptr bottom;
};

__attribute__((
    tls_model("initial-exec"))) THREADLOCAL ThreadStackBounds tls_stack_bounds;

}  // namespace

void BufferedStackTrace::UnwindImpl(uptr pc, uptr bp, void* context,
                                    bool request_fast, u32 max_depth) {
  bool fast = StackTrace::WillUseFastUnwind(request_fast);
  if (fast && LIKELY(__copyprof::copyprof_is_initialized)) {
    if (UNLIKELY(tls_stack_bounds.top == 0)) {
      // Guard against re-entrancy while `GetThreadStackTopAndBottom` queries
      // pthread attributes (which may allocate).
      tls_stack_bounds.top = 1;
      GetThreadStackTopAndBottom(/*at_initialization=*/false,
                                 &tls_stack_bounds.top,
                                 &tls_stack_bounds.bottom);
    }
    if (LIKELY(tls_stack_bounds.top > 1)) {
      Unwind(max_depth, pc, bp, context, tls_stack_bounds.top,
             tls_stack_bounds.bottom, /*request_fast_unwind=*/true);
      return;
    }
  }
  Unwind(max_depth, pc, bp, context, 0, 0,
         StackTrace::WillUseFastUnwind(false));
}

}  // namespace __sanitizer
