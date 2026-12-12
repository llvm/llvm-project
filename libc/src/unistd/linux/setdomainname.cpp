//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Linux implementation of setdomainname.
///
//===----------------------------------------------------------------------===//

#include "src/unistd/setdomainname.h"

#include "hdr/types/size_t.h"
#include "src/__support/OSUtil/linux/syscall_wrappers/setdomainname.h"
#include "src/__support/common.h"
#include "src/__support/error_or.h"
#include "src/__support/libc_errno.h"
#include "src/__support/macros/config.h"

namespace LIBC_NAMESPACE_DECL {

LLVM_LIBC_FUNCTION(int, setdomainname, (const char *name, size_t len)) {
  ErrorOr<int> result = linux_syscalls::setdomainname(name, len);
  if (!result.has_value()) {
    libc_errno = result.error();
    return -1;
  }
  return *result;
}

} // namespace LIBC_NAMESPACE_DECL
