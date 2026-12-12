//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Implementation header for mbrtoc16
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_WCHAR_MBRTOC16_H
#define LLVM_LIBC_SRC___SUPPORT_WCHAR_MBRTOC16_H

#include "hdr/errno_macros.h"
#include "hdr/types/char16_t.h"
#include "hdr/types/char8_t.h"
#include "hdr/types/size_t.h"
#include "src/__support/common.h"
#include "src/__support/error_or.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/null_check.h"
#include "src/__support/wchar/character_converter.h"
#include "src/__support/wchar/mbstate.h"

namespace LIBC_NAMESPACE_DECL {
namespace internal {

LIBC_INLINE ErrorOr<size_t> mbrtoc16(char16_t *__restrict pc16,
                                     const char *__restrict src_ptr,
                                     size_t max_src_bytes,
                                     mbstate *__restrict ps) {
  LIBC_CRASH_ON_NULLPTR(ps);

  CharacterConverter char_conv(ps);
  if (!char_conv.isValidState())
    return Error(EINVAL);
  if (src_ptr == nullptr) {
    pc16 = nullptr;
    src_ptr = "";
    max_src_bytes = 1;
  }
  size_t i = 0;
  // If we still have the lower part to write, don't read yet (UTF-16)
  if (!char_conv.isPartiallyPopping()) {
    // Reading in bytes until we have a complete char32 or error
    for (; i < max_src_bytes && !char_conv.isFull(); ++i) {
      int err = char_conv.push(static_cast<char8_t>(src_ptr[i]));
      // Encoding error
      if (err != 0)
        return Error(err);
    }
  }
  if (!char_conv.isFull() && !char_conv.isPartiallyPopping()) {
    // We haven't read in a full char32 yet.
    // Incomplete but potentially valid
    return (size_t)-2;
  }
  auto c16 = char_conv.pop_utf16();
  if (!c16.has_value()) {
    return Error(c16.error());
  }
  if (pc16 != nullptr)
    *pc16 = c16.value();
  if (i == 0) {
    // lower part written, no input processed
    return (size_t)-3;
  }
  // null terminator -> return 0
  if (c16.value() == u'\0')
    return 0;
  return i;
}

} // namespace internal

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_WCHAR_MBRTOC16_H
