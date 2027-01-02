//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Implementation of c16rtomb
///
//===----------------------------------------------------------------------===//

#include "src/uchar/c16rtomb.h"

#include "hdr/limits_macros.h"
#include "hdr/types/char16_t.h"
#include "hdr/types/mbstate_t.h"
#include "src/__support/common.h"
#include "src/__support/libc_errno.h"
#include "src/__support/macros/config.h"
#include "src/__support/wchar/c16rtomb.h"
#include "src/__support/wchar/mbstate.h"

namespace LIBC_NAMESPACE_DECL {

LLVM_LIBC_FUNCTION(size_t, c16rtomb,
                   (char *__restrict s, char16_t c16,
                    mbstate_t *__restrict ps)) {
  static internal::mbstate internal_mbstate;

  // when s is nullptr, this is equivalent to c16rtomb(buf, u'\0', ps)
  char buf[MB_LEN_MAX];
  if (s == nullptr) {
    s = buf;
    c16 = u'\0';
  }

  auto result = internal::c16rtomb(
      s, c16,
      ps == nullptr ? &internal_mbstate
                    : reinterpret_cast<internal::mbstate *>(ps));

  if (!result.has_value()) {
    libc_errno = result.error();
    return -1;
  }

  return result.value();
}

} // namespace LIBC_NAMESPACE_DECL
