//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Linux implementation of times.
///
//===----------------------------------------------------------------------===//

#include "src/sys/times/times.h"

#include "hdr/types/clock_t.h"
#include "hdr/types/struct_tms.h"
#include "src/__support/OSUtil/linux/syscall_wrappers/times.h"
#include "src/__support/common.h"
#include "src/__support/libc_errno.h"
#include "src/__support/macros/config.h"

namespace LIBC_NAMESPACE_DECL {

LLVM_LIBC_FUNCTION(clock_t, times, (tms * info)) {
  auto result = linux_syscalls::times(info);
  if (!result) {
    libc_errno = result.error();
    return -1;
  }
  return *result;
}

} // namespace LIBC_NAMESPACE_DECL
