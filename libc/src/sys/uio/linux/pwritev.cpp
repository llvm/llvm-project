//===-- Linux implementation of pwritev -----------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Linux implementation of pwritev.
///
//===----------------------------------------------------------------------===//

#include "src/sys/uio/pwritev.h"

#include "hdr/stdint_proxy.h"
#include "hdr/types/off_t.h"
#include "hdr/types/ssize_t.h"
#include "hdr/types/struct_iovec.h"
#include "src/__support/CPP/bit.h"
#include "src/__support/OSUtil/linux/syscall.h"
#include "src/__support/common.h"
#include "src/__support/libc_errno.h"
#include "src/__support/macros/config.h"
#include <sys/syscall.h> // For syscall numbers.

namespace LIBC_NAMESPACE_DECL {

LLVM_LIBC_FUNCTION(ssize_t, pwritev,
                   (int fd, const struct iovec *iov, int iovcnt,
                    off_t offset)) {
  unsigned long pos_l = static_cast<unsigned long>(offset);
  unsigned long pos_h = 0;
  if constexpr (sizeof(long) == sizeof(uint32_t) &&
                sizeof(off_t) == sizeof(uint64_t)) {
    const uint64_t bits = cpp::bit_cast<uint64_t>(offset);
    pos_l = static_cast<unsigned long>(bits & UINT32_MAX);
    pos_h = static_cast<unsigned long>(bits >> 32);
  }
  auto result = linux_syscalls::syscall_checked<ssize_t>(SYS_pwritev, fd, iov,
                                                         iovcnt, pos_l, pos_h);
  if (!result) {
    libc_errno = result.error();
    return -1;
  }
  return result.value();
}

} // namespace LIBC_NAMESPACE_DECL
