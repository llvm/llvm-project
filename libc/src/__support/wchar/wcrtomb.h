//===-- Implementation header for wcrtomb ---------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC__SUPPORT_WCHAR_WCRTOMB_H
#define LLVM_LIBC_SRC__SUPPORT_WCHAR_WCRTOMB_H

#include "hdr/errno_macros.h"
#include "hdr/types/char8_t.h"
#include "hdr/types/size_t.h"
#include "hdr/types/wchar_t.h"
#include "src/__support/common.h"
#include "src/__support/error_or.h"
#include "src/__support/libc_assert.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/null_check.h"
#include "src/__support/macros/properties/types.h"
#include "src/__support/wchar/character_converter.h"
#include "src/__support/wchar/mbstate.h"
#include "src/__support/wchar/utf16_mode.h"

namespace LIBC_NAMESPACE_DECL {
namespace internal {

LIBC_INLINE ErrorOr<size_t> wcrtomb(char *__restrict dest_ptr, wchar_t wc,
                                    mbstate *__restrict ps) {
  LIBC_CRASH_ON_NULLPTR(ps);
  CharacterConverter char_conv(ps);
  if (dest_ptr == nullptr)
    wc = {};

  if (!char_conv.isValidState())
    return Error(EINVAL);

#if defined(LIBC_TYPES_WCHAR_T_IS_UTF16)
  if (!char_conv.isEmpty()) {
    // don't allow a complete char32 spanning over 2 consecutive calls of char16
    char_conv.clear();
    return Error(EILSEQ);
  }
#endif

  LIBC_ASSERT(char_conv.isEmpty());
  int status = char_conv.push(wc);
  if (status != 0)
    return Error(status);

#if defined(LIBC_TYPES_WCHAR_T_IS_UTF16)
  if (!char_conv.isFull()) {
    // don't allow a complete char32 spanning over 2 consecutive calls of
    // char16
    char_conv.clear();
    return Error(EILSEQ);
  }
#endif

  size_t count = 0;
  for (; !char_conv.isEmpty(); ++count) {
    auto utf8 =
        char_conv.pop_utf8(); // can never fail as long as the push succeeded
    LIBC_ASSERT(utf8.has_value());

    if (dest_ptr != nullptr) {
      *dest_ptr = static_cast<char>(utf8.value());
      dest_ptr++;
    }
  }
  return count;
}

} // namespace internal
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC__SUPPORT_WCHAR_WCRTOMB_H
