//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Linux implementation of recvmsg.
///
//===----------------------------------------------------------------------===//
#include "src/sys/socket/recvmsg.h"
#include "hdr/types/ssize_t.h"
#include "hdr/types/struct_msghdr.h"
#include "src/__support/OSUtil/linux/syscall_wrappers/recvmsg.h"
#include "src/__support/common.h"
#include "src/__support/libc_errno.h"
#include "src/__support/macros/sanitizer.h"

namespace LIBC_NAMESPACE_DECL {

LLVM_LIBC_FUNCTION(ssize_t, recvmsg, (int sockfd, msghdr *msg, int flags)) {
  auto result = linux_syscalls::recvmsg(sockfd, msg, flags);
  if (!result.has_value()) {
    libc_errno = result.error();
    return -1;
  }

  // The sanitizer recvmsg syscall hook unpoisons msg_iov and msg_control, but
  // not msg itself or msg_name.
  LIBC_MSAN_UNPOISON(msg, sizeof(msghdr));
  LIBC_MSAN_UNPOISON(msg->msg_name, msg->msg_namelen);

  return result.value();
}

} // namespace LIBC_NAMESPACE_DECL
