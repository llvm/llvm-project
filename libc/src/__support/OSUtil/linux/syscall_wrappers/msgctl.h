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

#include "hdr/sys_ipc_macros.h"
#include "hdr/sys_msg_macros.h"
#include "hdr/types/struct_msqid_ds.h"
#include "src/__support/OSUtil/linux/syscall.h" // syscall_checked
#include "src/__support/common.h"
#include "src/__support/error_or.h"
#include "src/__support/macros/config.h"

#include <sys/syscall.h> // For syscall numbers

namespace LIBC_NAMESPACE_DECL {
namespace linux_syscalls {

LIBC_INLINE ErrorOr<int> msgctl(int msqid, int cmd, struct msqid_ds *buf) {
  if constexpr (sizeof(long) == 8) {
    return syscall_checked<int>(SYS_msgctl, msqid, cmd, buf);
  } else {
    // On 32-bit Linux, kernel struct msqid64_ds (<asm-generic/msgbuf.h>) splits
    // 64-bit timestamps into 32-bit aligned (low, high) unsigned long pairs
    // after the 36-byte ipc64_perm, whereas userspace struct msqid_ds uses
    // 64-bit time_t.
    struct KernelMsqid64Ds32 {
      struct ipc_perm msg_perm;
      unsigned long msg_stime;
      unsigned long msg_stime_high;
      unsigned long msg_rtime;
      unsigned long msg_rtime_high;
      unsigned long msg_ctime;
      unsigned long msg_ctime_high;
      unsigned long msg_cbytes;
      unsigned long msg_qnum;
      unsigned long msg_qbytes;
      pid_t msg_lspid;
      pid_t msg_lrpid;
      unsigned long __unused4;
      unsigned long __unused5;
    };

    constexpr int KERNEL_IPC_64 = 0x100;
    int kcmd = cmd | KERNEL_IPC_64;
    if (buf == nullptr)
      return syscall_checked<int>(SYS_msgctl, msqid, kcmd, nullptr);

    switch (cmd) {
    case IPC_SET: {
      KernelMsqid64Ds32 kbuf{};
      kbuf.msg_perm = buf->msg_perm;
      kbuf.msg_qbytes = buf->msg_qbytes;
      return syscall_checked<int>(SYS_msgctl, msqid, kcmd, &kbuf);
    }
    case IPC_STAT:
#ifdef MSG_STAT
    case MSG_STAT:
#endif
#ifdef MSG_STAT_ANY
    case MSG_STAT_ANY:
#endif
    {
      KernelMsqid64Ds32 kbuf{};
      ErrorOr<int> ret = syscall_checked<int>(SYS_msgctl, msqid, kcmd, &kbuf);
      if (!ret)
        return ret;
      buf->msg_perm = kbuf.msg_perm;
      auto combine_time = [](unsigned long lo, unsigned long hi) -> time_t {
        if constexpr (sizeof(time_t) > 4)
          return (static_cast<time_t>(hi) << 32) | lo;
        else
          return static_cast<time_t>(lo);
      };
      buf->msg_stime = combine_time(kbuf.msg_stime, kbuf.msg_stime_high);
      buf->msg_rtime = combine_time(kbuf.msg_rtime, kbuf.msg_rtime_high);
      buf->msg_ctime = combine_time(kbuf.msg_ctime, kbuf.msg_ctime_high);
      buf->msg_cbytes = kbuf.msg_cbytes;
      buf->msg_qnum = kbuf.msg_qnum;
      buf->msg_qbytes = kbuf.msg_qbytes;
      buf->msg_lspid = kbuf.msg_lspid;
      buf->msg_lrpid = kbuf.msg_lrpid;
      return ret;
    }
    default:
      return syscall_checked<int>(SYS_msgctl, msqid, kcmd, buf);
    }
  }
}

} // namespace linux_syscalls
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_OSUTIL_SYSCALL_WRAPPERS_MSGCTL_H
