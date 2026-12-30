//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Syscall wrapper for times.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_OSUTIL_LINUX_SYSCALL_WRAPPERS_TIMES_H
#define LLVM_LIBC_SRC___SUPPORT_OSUTIL_LINUX_SYSCALL_WRAPPERS_TIMES_H

#include "hdr/types/clock_t.h"
#include "hdr/types/struct_tms.h"
#include "src/__support/OSUtil/linux/syscall.h" // For syscall_checked
#include "src/__support/common.h"
#include "src/__support/error_or.h"
#include "src/__support/macros/config.h"
#include <sys/syscall.h> // For syscall numbers

namespace LIBC_NAMESPACE_DECL {
namespace linux_syscalls {

LIBC_INLINE ErrorOr<clock_t> times(tms *info) {
  // In Linux, long is 4 bytes on 32-bit systems and 8 bytes on 64-bit systems.
  // For 32-bit long, the tick count can periodically reach errno range and be
  // read as an error mistakenly, so it is disabled on 32 bit.
  // 64-bit is ok because it takes a few billion years.
  // TODO: Detect valid tick counts in errno range so we can run it on 32-bit
  // systems.
  static_assert(sizeof(long) >= 8,
                "syscall_checked can return a valid tick number "
                "in the errno range, on 32-bit systems.");

  LIBC_SANITIZER_SYSCALL_PRE(times, info);
  auto syscall_ret = syscall_checked<clock_t>(SYS_times, info);
  LIBC_SANITIZER_SYSCALL_POST(times, syscall_result_to_long(syscall_ret), info);
  return syscall_ret;
}

} // namespace linux_syscalls
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_OSUTIL_LINUX_SYSCALL_WRAPPERS_TIMES_H
