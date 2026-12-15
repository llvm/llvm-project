//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Linux syscall wrapper for fanotify_mark.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_OSUTIL_LINUX_SYSCALL_WRAPPERS_FANOTIFY_MARK_H
#define LLVM_LIBC_SRC___SUPPORT_OSUTIL_LINUX_SYSCALL_WRAPPERS_FANOTIFY_MARK_H

#include "hdr/stdint_proxy.h"
#include "src/__support/OSUtil/linux/syscall.h"
#include "src/__support/common.h"
#include "src/__support/endian_internal.h"
#include "src/__support/error_or.h"
#include "src/__support/macros/config.h"
#include <sys/syscall.h>

namespace LIBC_NAMESPACE_DECL {
namespace linux_syscalls {

LIBC_INLINE ErrorOr<int> fanotify_mark(int fanotify_fd, unsigned int flags,
                                       uint64_t mask, int dirfd,
                                       const char *pathname) {
  if constexpr (sizeof(long) == sizeof(uint32_t)) {
    long mask_low = static_cast<long>(mask & UINT32_MAX);
    long mask_high = static_cast<long>(mask >> 32);
    if constexpr (Endian::IS_LITTLE) {
      return syscall_checked<int>(SYS_fanotify_mark, fanotify_fd, flags,
                                  mask_low, mask_high, dirfd, pathname);
    } else {
      return syscall_checked<int>(SYS_fanotify_mark, fanotify_fd, flags,
                                  mask_high, mask_low, dirfd, pathname);
    }
  } else {
    return syscall_checked<int>(SYS_fanotify_mark, fanotify_fd, flags, mask,
                                dirfd, pathname);
  }
}

} // namespace linux_syscalls
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_OSUTIL_LINUX_SYSCALL_WRAPPERS_FANOTIFY_MARK_H
