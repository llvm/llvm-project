//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Implementation of perror.
///
//===----------------------------------------------------------------------===//

#include "src/stdio/perror.h"

#include "src/__support/CPP/string_view.h"
#include "src/__support/StringUtil/error_to_string.h"
#include "src/__support/common.h"
#include "src/__support/libc_errno.h"
#include "src/__support/macros/config.h"
#include "src/stdio/perror_internal.h"

namespace LIBC_NAMESPACE_DECL {

LLVM_LIBC_FUNCTION(void, perror, (const char *str)) {
  cpp::string_view prefix = str ? str : "";
  const cpp::string_view chunks[] = {
      prefix,
      prefix.empty() ? "" : ": ",
      get_error_string(libc_errno),
      "\n",
  };
  if (int write_err = internal::write_perror(chunks))
    libc_errno = write_err;
}

} // namespace LIBC_NAMESPACE_DECL
