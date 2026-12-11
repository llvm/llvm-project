//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Syscall wrapper for msgctl.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_OSUTIL_SYSCALL_WRAPPERS_MSGCTL_H
#define LLVM_LIBC_SRC___SUPPORT_OSUTIL_SYSCALL_WRAPPERS_MSGCTL_H

#include "hdr/types/struct_msqid_ds.h"
#include "src/__support/OSUtil/linux/syscall.h" // syscall_checked
#include "src/__support/common.h"
#include "src/__support/error_or.h"
#include "src/__support/macros/config.h"

#include <sys/syscall.h> // For syscall numbers

namespace LIBC_NAMESPACE_DECL {
namespace linux_syscalls {

// On LP64 Linux architectures, SYS_msgctl always uses the msqid64_ds layout
// (ksys_msgctl(..., IPC_64)), so no IPC_64 flag is needed.
LIBC_INLINE ErrorOr<int> msgctl(int msqid, int cmd, struct msqid_ds *buf) {
  static_assert(sizeof(long) == 8 && sizeof(void *) == 8,
                "SYS_msgctl wrapper assumes LP64 msqid64_ds layout");
  return syscall_checked<int>(SYS_msgctl, msqid, cmd, buf);
}

} // namespace linux_syscalls
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_OSUTIL_SYSCALL_WRAPPERS_MSGCTL_H
