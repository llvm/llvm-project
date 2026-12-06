//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Cleanup-safe callonce guard shared by pthread_once and C11 call_once.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_THREADS_CALLONCE_CLEANUP_H
#define LLVM_LIBC_SRC___SUPPORT_THREADS_CALLONCE_CLEANUP_H

#include "hdr/types/struct___pthread_cleanup_frame.h"
#include "src/__support/libc_assert.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/threads/callonce.h"
#include "src/__support/threads/thread.h"
#include "src/__support/threads/thread_attributes.h"

namespace LIBC_NAMESPACE_DECL {
namespace callonce_impl {

// Cleanup handler invoked if the initialization callback terminates early via
// pthread_exit() or thrd_exit(). Resets the flag to NOT_CALLED and wakes any
// waiting callers so another thread takes over initialization.
LIBC_INLINE void cleanup_once_flag(void *arg) {
  reset_after_abort(static_cast<CallOnceFlag *>(arg));
}

// RAII guard policy for user-facing pthread_once() and call_once(). Registers a
// cleanup frame on the calling thread's cleanup_stack before invoking the
// callback and pops it upon normal return.
//
// Precondition: llvm-libc is built with -fno-exceptions, so init_routine must
// not unwind past callonce_slowpath() via C++ exceptions or longjmp(); the
// stack-allocated __pthread_cleanup_frame is unlinked only by normal return or
// thread_exit().
class CleanupCallOnceGuard {
  ThreadAttributes *attrib = nullptr;
  __pthread_cleanup_frame frame{};

public:
  LIBC_INLINE explicit CleanupCallOnceGuard(CallOnceFlag *flag)
      : attrib(current_thread().attrib) {
    if (attrib != nullptr) {
      frame.__routine = &cleanup_once_flag;
      frame.__arg = flag;
      attrib->cleanup_stack.push(&frame);
    }
  }

  CleanupCallOnceGuard(const CleanupCallOnceGuard &) = delete;
  CleanupCallOnceGuard &operator=(const CleanupCallOnceGuard &) = delete;

  LIBC_INLINE ~CleanupCallOnceGuard() {
    if (attrib != nullptr) {
      [[maybe_unused]] __pthread_cleanup_frame *popped =
          attrib->cleanup_stack.pop();
      LIBC_ASSERT(popped == &frame &&
                  "Unbalanced pthread cleanup frame inside callonce callback");
    }
  }
};

} // namespace callonce_impl
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_THREADS_CALLONCE_CLEANUP_H
