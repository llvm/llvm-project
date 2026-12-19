//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Linux implementation of callonce fast and slow paths.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_THREADS_LINUX_CALLONCE_H
#define LLVM_LIBC_SRC___SUPPORT_THREADS_LINUX_CALLONCE_H

#include "src/__support/CPP/atomic.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/threads/linux/futex_utils.h"
#include "src/__support/threads/linux/futex_word.h"

namespace LIBC_NAMESPACE_DECL {
using CallOnceFlag = Futex;

namespace callonce_impl {
static constexpr FutexWordType NOT_CALLED = 0x0;
static constexpr FutexWordType START = 0x11;
static constexpr FutexWordType WAITING = 0x22;
static constexpr FutexWordType FINISH = 0x33;

struct NoopCallOnceGuard {
  LIBC_INLINE constexpr explicit NoopCallOnceGuard(CallOnceFlag *) {}
  NoopCallOnceGuard(const NoopCallOnceGuard &) = delete;
  NoopCallOnceGuard &operator=(const NoopCallOnceGuard &) = delete;
  LIBC_INLINE constexpr void dismiss() {}
};

// Resets |flag| to NOT_CALLED and wakes all waiting callers if the active
// initializer exits early before finishing the callback.
LIBC_INLINE void reset_after_abort(CallOnceFlag *flag) {
  if (flag->exchange(NOT_CALLED, cpp::MemoryOrder::RELEASE) == WAITING)
    flag->notify_all();
}

// Acquire ordering pairs with the release exchange to FINISH so callers on
// weakly ordered architectures observe all writes made by the callback.
LIBC_INLINE bool callonce_fastpath(CallOnceFlag *flag) {
  return flag->load(cpp::MemoryOrder::ACQUIRE) == FINISH;
}

template <class Guard = NoopCallOnceGuard, class CallOnceCallback>
LIBC_NOINLINE LIBC_COLD int callonce_slowpath(CallOnceFlag *flag,
                                              CallOnceCallback callback) {
  FutexWordType status = NOT_CALLED;
  do {
    if (flag->compare_exchange_strong(status, START, cpp::MemoryOrder::ACQUIRE,
                                      cpp::MemoryOrder::ACQUIRE)) {
      {
        Guard guard(flag);
        callback();
        guard.dismiss();
      }
      if (flag->exchange(FINISH, cpp::MemoryOrder::RELEASE) == WAITING)
        flag->notify_all();
      return 0;
    }

    // Loop until FINISH is observed with acquire ordering so spurious futex
    // wakeups cannot return before the callback completes.  If the active
    // initializer resets the flag back to NOT_CALLED (for example, when
    // init_routine exits early via pthread_exit or thrd_exit), exit the wait
    // loop so the outer CAS retries and a waiting thread takes over
    // initialization.
    while (status != FINISH && status != NOT_CALLED) {
      if (status == START && !flag->compare_exchange_strong(
                                 status, WAITING, cpp::MemoryOrder::ACQUIRE,
                                 cpp::MemoryOrder::ACQUIRE))
        continue;
      flag->wait(WAITING);
      status = flag->load(cpp::MemoryOrder::ACQUIRE);
    }
  } while (status != FINISH);
  return 0;
}
} // namespace callonce_impl

} // namespace LIBC_NAMESPACE_DECL
#endif // LLVM_LIBC_SRC___SUPPORT_THREADS_LINUX_CALLONCE_H
