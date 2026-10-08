//===-- Implementation header for mbrtowc function --------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_WCHAR_MBRTOWC
#define LLVM_LIBC_SRC___SUPPORT_WCHAR_MBRTOWC

#include "hdr/errno_macros.h"
#include "hdr/types/char8_t.h"
#include "hdr/types/size_t.h"
#include "hdr/types/wchar_t.h"
#include "src/__support/common.h"
#include "src/__support/error_or.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/null_check.h"
#include "src/__support/macros/properties/types.h"
#include "src/__support/wchar/character_converter.h"
#include "src/__support/wchar/mbstate.h"
#include "src/__support/wchar/utf16_mode.h"

namespace LIBC_NAMESPACE_DECL {
namespace internal {

LIBC_INLINE ErrorOr<size_t> mbrtowc(wchar_t *__restrict pwc,
                                    const char *__restrict src_ptr,
                                    size_t max_src_bytes,
                                    mbstate *__restrict ps) {
  LIBC_CRASH_ON_NULLPTR(ps);
  CharacterConverter char_conv(ps);
  if (!char_conv.isValidState())
    return Error(EINVAL);

#if defined(LIBC_TYPES_WCHAR_T_IS_UTF16)
  if (char_conv.isPartiallyPopping()) {
    // don't allow a complete char32 spanning over 2 consecutive calls of char16
    char_conv.clear();
    return Error(EILSEQ);
  }
#endif

  char empty_src = '\0';
  if (src_ptr == nullptr) {
    pwc = nullptr;
    src_ptr = &empty_src;
    max_src_bytes = 1;
  }

  size_t i = 0;
  // Reading in bytes until we have a complete char32 or error
  for (; i < max_src_bytes && !char_conv.isFull(); ++i) {
    int err = char_conv.push(static_cast<char8_t>(src_ptr[i]));
    // Encoding error
    if (err != 0)
      return Error(err);
  }
  if (!char_conv.isFull()) {
    // We haven't read in a full char32 yet.
    // Incomplete but potentially valid
    return (size_t)-2;
  }
  auto result = char_conv.pop_wchar();
  if (!result.has_value()) {
    return Error(result.error());
  }
#if defined(LIBC_TYPES_WCHAR_T_IS_UTF16)
  if (!char_conv.isEmpty()) {
    // don't allow a complete char32 spanning over 2 consecutive calls of char16
#if LIBC_COPT_WCHAR_UTF16_MODE == LIBC_WCHAR_UTF16_MODE_WINDOWS
    char_conv.clear();
    char_conv.push(U'\xFFFD');
    result = char_conv.pop_wchar();
#else // LIBC_COPT_WCHAR_UTF16_MODE != LIBC_WCHAR_UTF16_MODE_WINDOWS
    char_conv.clear();
    return Error(EILSEQ);
#endif
  }
#endif
  if (pwc != nullptr)
    *pwc = result.value();
  // null terminator -> return 0
  if (result.value() == L'\0')
    return 0;
  return i;
}

} // namespace internal

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_WCHAR_MBRTOWC
