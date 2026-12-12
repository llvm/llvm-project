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

#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/threads/callonce.h"
#include "src/__support/threads/cleanup_scope.h"

namespace LIBC_NAMESPACE_DECL {
namespace callonce_impl {

// Cleanup handler invoked if the initialization callback terminates early via
// pthread_exit(), thrd_exit(), or stack unwinding. Resets the flag to
// NOT_CALLED and wakes any waiting callers so another thread takes over
// initialization.
LIBC_INLINE void cleanup_once_flag(void *arg) {
  reset_after_abort(static_cast<CallOnceFlag *>(arg));
}

// RAII guard policy for user-facing pthread_once() and call_once(). Arms a
// CleanupScope before invoking the callback and disarms it via dismiss() once
// the callback returns normally.
class CleanupCallOnceGuard {
  CleanupScope scope;

public:
  LIBC_INLINE explicit CleanupCallOnceGuard(CallOnceFlag *flag)
      : scope(&cleanup_once_flag, flag) {}

  CleanupCallOnceGuard(const CleanupCallOnceGuard &) = delete;
  CleanupCallOnceGuard &operator=(const CleanupCallOnceGuard &) = delete;

  LIBC_INLINE void dismiss() { scope.dismiss(); }
};

} // namespace callonce_impl
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_THREADS_CALLONCE_CLEANUP_H
