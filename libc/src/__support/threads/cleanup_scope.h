//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// RAII cleanup scope for internal thread-exit and unwind recovery.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_THREADS_CLEANUP_SCOPE_H
#define LLVM_LIBC_SRC___SUPPORT_THREADS_CLEANUP_SCOPE_H

#include "hdr/types/struct___pthread_cleanup_frame.h"
#include "src/__support/libc_assert.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/threads/tcb.h"
#include "src/__support/threads/thread_attributes.h"

namespace LIBC_NAMESPACE_DECL {

// RAII scope that invokes |routine(arg)| unless dismiss() is called before
// leaving the scope or exiting the thread early.
//
// In the current non-unwinding build, this registers a __pthread_cleanup_frame
// on the calling thread's cleanup_stack so thread_exit() drains it without
// running destructors, while leaving the scope without calling dismiss() (for
// example, via an early return or future stack unwinding) pops the frame and
// runs |routine(arg)| in the destructor.  In an unwinding flavor of libc, this
// class can drop cleanup_stack registration in lockstep with
// pthread_cleanup_push without changing callers.
class CleanupScope {
  ThreadAttributes *attrib = nullptr;
  __pthread_cleanup_frame frame{};

  LIBC_INLINE void pop_frame() {
    if (attrib != nullptr) {
      [[maybe_unused]] __pthread_cleanup_frame *popped =
          attrib->cleanup_stack.pop();
      LIBC_ASSERT(popped == &frame &&
                  "Unbalanced pthread cleanup frame inside CleanupScope");
    }
  }

public:
  using Routine = void (*)(void *);

  LIBC_INLINE CleanupScope(Routine routine, void *arg)
      : attrib(get_current_thread_attrib()) {
    if (routine == nullptr)
      return;
    frame.__routine = routine;
    frame.__arg = arg;
    frame.__next = nullptr;
    if (attrib != nullptr)
      attrib->cleanup_stack.push(&frame);
  }

  CleanupScope(const CleanupScope &) = delete;
  CleanupScope &operator=(const CleanupScope &) = delete;

  LIBC_INLINE void dismiss() {
    if (frame.__routine == nullptr)
      return;
    pop_frame();
    frame.__routine = nullptr;
  }

  LIBC_INLINE ~CleanupScope() {
    if (frame.__routine == nullptr)
      return;
    Routine routine = frame.__routine;
    void *arg = frame.__arg;
    pop_frame();
    frame.__routine = nullptr;
    routine(arg);
  }
};

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_THREADS_CLEANUP_SCOPE_H
