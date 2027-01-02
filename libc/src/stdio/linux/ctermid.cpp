//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Linux implementation of ctermid.
///
//===----------------------------------------------------------------------===//

#include "src/stdio/ctermid.h"

#include "hdr/stdio_macros.h" // L_ctermid
#include "src/__support/CPP/string_view.h"
#include "src/__support/common.h"
#include "src/__support/macros/config.h"
#include "src/string/memory_utils/inline_memcpy.h"

namespace LIBC_NAMESPACE_DECL {
LLVM_LIBC_FUNCTION(char *, ctermid, (char *s)) {
  constexpr cpp::string_view LOCATION = "/dev/tty";
  if (s == nullptr) {
    return const_cast<char *>(LOCATION.data());
  }
  // Add 1 to LOCATION.size() to copy the \0 character at the end too.
  static_assert(LOCATION.size() + 1 <= L_ctermid, "L_ctermid too small");
  inline_memcpy(s, LOCATION.data(), LOCATION.size() + 1);
  return s;
}
} // namespace LIBC_NAMESPACE_DECL
