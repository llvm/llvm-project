//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Internal helpers for Linux signal handling and rt_sigaction conversion.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC_SIGNAL_LINUX_SIGNAL_UTILS_H
#define LLVM_LIBC_SRC_SIGNAL_LINUX_SIGNAL_UTILS_H

#include "hdr/signal_macros.h"
#include "hdr/types/siginfo_t.h"
#include "hdr/types/sigset_t.h"
#include "hdr/types/size_t.h"
#include "hdr/types/struct_sigaction.h"
#include "src/__support/OSUtil/linux/sigmask.h"
#include "src/__support/OSUtil/linux/vdso.h"
#include "src/__support/OSUtil/syscall.h" // For internal syscall function.
#include "src/__support/common.h"
#include "src/__support/error_or.h"
#include "src/__support/macros/config.h"
#include "src/__support/threads/raw_rwlock.h"

#include <sys/syscall.h> // For syscall numbers.

namespace LIBC_NAMESPACE_DECL {

#ifdef SA_RESTORER
extern "C" void __restore_rt();
#endif // SA_RESTORER

// The POSIX definition of struct sigaction and the sigaction data structure
// expected by the rt_sigaction syscall differ in their definition. So, we
// define the equivalent of the what the kernel expects to help with making
// the rt_sigaction syscall.
//
// NOTE: Though the kernel definition does not have a union to include the
// handler taking siginfo_t * argument, one can set sa_handler to sa_sigaction
// if SA_SIGINFO is set in sa_flags. Like the kernel, we only have sa_restorer
// where SA_RESTORER is defined.
struct KernelSigaction {
  LIBC_INLINE KernelSigaction &operator=(const struct sigaction &sa) {
    sa_flags = sa.sa_flags;
#ifdef SA_RESTORER
    sa_restorer = sa.sa_restorer;
#endif // SA_RESTORER
    sa_mask = sa.sa_mask;
    if (sa_flags & SA_SIGINFO) {
      sa_sigaction = sa.sa_sigaction;
    } else {
      sa_handler = sa.sa_handler;
    }
    return *this;
  }

  LIBC_INLINE operator struct sigaction() const {
    struct sigaction sa{};
    sa.sa_flags = static_cast<int>(sa_flags);
    sa.sa_mask = sa_mask;
#ifdef SA_RESTORER
    sa.sa_restorer = sa_restorer;
#endif // SA_RESTORER
    if (sa_flags & SA_SIGINFO)
      sa.sa_sigaction = sa_sigaction;
    else
      sa.sa_handler = sa_handler;
    return sa;
  }

  union {
    void (*sa_handler)(int);
    void (*sa_sigaction)(int, siginfo_t *, void *);
  };
  unsigned long sa_flags;
#ifdef SA_RESTORER
  void (*sa_restorer)(void);
#endif // SA_RESTORER
  // Our public definition of sigset_t matches that of the kernel's definition.
  // So, we can use the public sigset_t type here.
  sigset_t sa_mask;
};

// This guard is used to:
// 1. temporarily block the all signal, avoid post fork invalid state to be
//    exposed to async signal handlers.
// 2. ensure the ordering between sigaction and fork/spawn, so that forked
//    processes can see modification from a just returned concurrent call.
class SigAbortGuard {
private:
  sigset_t old_mask;
  LIBC_INLINE_VAR static RawRwLock abort_lock;

public:
  LIBC_INLINE SigAbortGuard(bool exclusive) : old_mask{} {
    // Signals must be blocked for as long as the lock is held. Otherwise, a
    // handler interrupting this thread could try to acquire the lock again
    // and deadlock.
    //
    // This uses a valid sigset_t size and internal storage. A failure here
    // would indicate a kernel ABI mismatch, which is not actionable here.
    (void)signals::block_all(&old_mask);

    RawRwLock::LockResult result = RawRwLock::LockResult::Success;
    do {
      if (exclusive)
        result = abort_lock.write_lock(cpp::nullopt);
      else
        result = abort_lock.read_lock(cpp::nullopt);
    } while (result == RawRwLock::LockResult::Overflow);
  }

  LIBC_INLINE ~SigAbortGuard() {
    (void)abort_lock.unlock();
    // This restores a previously saved mask from internal storage. A failure
    // here would likewise be a non-recoverable kernel ABI issue.
    (void)signals::set_mask(old_mask);
  }
};

LIBC_INLINE ErrorOr<int>
unchecked_sigaction(int signal, const struct sigaction *__restrict libc_new,
                    struct sigaction *__restrict libc_old) {
  KernelSigaction kernel_new;
  if (libc_new) {
    kernel_new = *libc_new;
#ifdef SA_RESTORER
    vdso::TypedSymbol<vdso::VDSOSym::RTSigReturn> rt_sigreturn;
    if (!(kernel_new.sa_flags & SA_RESTORER)) {
      vdso::TypedSymbol<vdso::VDSOSym::RTSigReturn> rt_sigreturn;
      kernel_new.sa_flags |= SA_RESTORER;
      kernel_new.sa_restorer = rt_sigreturn ? rt_sigreturn.get() : __restore_rt;
    }
#endif // SA_RESTORER
  }

  KernelSigaction kernel_old{};
  int ret = LIBC_NAMESPACE::syscall_impl<int>(
      SYS_rt_sigaction, signal, libc_new ? &kernel_new : nullptr,
      libc_old ? &kernel_old : nullptr, sizeof(sigset_t));
  if (ret)
    return Error(-ret);

  if (libc_old)
    *libc_old = kernel_old;
  return 0;
}

LIBC_INLINE ErrorOr<int>
checked_sigaction(int signal, const struct sigaction *__restrict libc_new,
                  struct sigaction *__restrict libc_old) {
  if (signal <= 0 || signal >= NSIG)
    return Error(EINVAL);
  if (signal == SIGABRT) {
    SigAbortGuard guard(true);
    return unchecked_sigaction(signal, libc_new, libc_old);
  }
  return unchecked_sigaction(signal, libc_new, libc_old);
}

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC_SIGNAL_LINUX_SIGNAL_UTILS_H
