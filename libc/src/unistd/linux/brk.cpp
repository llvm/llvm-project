//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Linux implementation of brk.
///
//===----------------------------------------------------------------------===//

#include "src/unistd/brk.h"

#include "hdr/errno_macros.h"
#include "src/__support/OSUtil/linux/syscall_wrappers/brk.h"
#include "src/__support/common.h"
#include "src/__support/error_or.h"
#include "src/__support/libc_errno.h"
#include "src/__support/macros/config.h"

namespace LIBC_NAMESPACE_DECL {

LLVM_LIBC_FUNCTION(int, brk, (void *addr)) {
  ErrorOr<void *> result = linux_syscalls::brk(addr);
  if (!result.has_value()) {
    libc_errno = result.error();
    return -1;
  }
  if (result.value() != addr) {
    libc_errno = ENOMEM;
    return -1;
  }
  return 0;
}

} // namespace LIBC_NAMESPACE_DECL
