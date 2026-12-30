//===-- Implementation file for getauxval function --------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "src/sys/auxv/getauxval.h"
#include "src/__support/OSUtil/linux/auxv.h"
#include "src/__support/common.h"
#include "src/__support/libc_errno.h"

namespace LIBC_NAMESPACE_DECL {
LLVM_LIBC_FUNCTION(unsigned long, getauxval, (unsigned long id)) {
  if (cpp::optional<unsigned long> val = auxv::get(id))
    return *val;
  libc_errno = ENOENT;
  return 0;
}
} // namespace LIBC_NAMESPACE_DECL

// libgcc on aarch64 calls getauxval through the __getauxval alias (provided by
// glibc) to detect LSE atomics support.
#ifdef LIBC_COPT_PROVIDE_GNU_ALIASES
LLVM_LIBC_ADD_FUNCTION_C_ALIAS(getauxval, __getauxval);
#endif // LIBC_COPT_PROVIDE_GNU_ALIASES
