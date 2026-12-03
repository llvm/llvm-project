//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Linux implementation of quotactl.
///
//===----------------------------------------------------------------------===//

#include "src/sys/quota/quotactl.h"

#include "hdr/types/caddr_t.h"
#include "src/__support/OSUtil/linux/syscall_wrappers/quotactl.h"
#include "src/__support/common.h"
#include "src/__support/error_or.h"
#include "src/__support/libc_errno.h"
#include "src/__support/macros/config.h"

namespace LIBC_NAMESPACE_DECL {

LLVM_LIBC_FUNCTION(int, quotactl,
                   (int op, const char *special, int id, caddr_t addr)) {
  auto result = linux_syscalls::quotactl(op, special, id, addr);
  if (!result.has_value()) {
    libc_errno = result.error();
    return -1;
  }
  return *result;
}

} // namespace LIBC_NAMESPACE_DECL
