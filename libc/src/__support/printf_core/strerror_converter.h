//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Strerror (%m) converter for printf.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_PRINTF_CORE_STRERROR_CONVERTER_H
#define LLVM_LIBC_SRC___SUPPORT_PRINTF_CORE_STRERROR_CONVERTER_H

#include "src/__support/StringUtil/error_to_string.h"
#include "src/__support/macros/config.h"
#include "src/__support/printf_core/core_structs.h"
#include "src/__support/printf_core/int_converter.h"
#include "src/__support/printf_core/string_converter.h"
#include "src/__support/printf_core/writer.h"

namespace LIBC_NAMESPACE_DECL {
namespace printf_core {

template <OverflowMode mode, typename CharT>
LIBC_INLINE int convert_strerror(Writer<mode, CharT> *writer,
                                 const FormatSection<CharT> &to_conv) {
  const int error_num = static_cast<int>(to_conv.conv_val_raw);

  // The %m conversion takes no arguments passes the result of strerror(errno)
  // to a string conversion (including all options). If the alternate form flag
  // is set, then if errno is a valid error number the string of the errno macro
  // is passed to a string conversion, else the integer value of errno is passed
  // to an integer conversion.

  // It's assumed that errno is passed in to_conv.conv_val_raw.

  // normal form
  if ((to_conv.flags & FormatFlags::ALTERNATE_FORM) == 0) {
    char strerror_buff[64];
    const char *strerror_result = get_error_string(error_num, strerror_buff);
    return convert_string(writer, to_conv, strerror_result);
  }

  // Alternate form (%#m) formats known errno values as their macro name via
  // convert_string, and unknown values as decimal integers via convert_int.
  // errno == 0 has no macro name, but try_get_errno_name(0) returns "0", so it
  // takes the convert_string path rather than convert_int. Plain %#m still
  // prints "0", though string rules apply to precision and integer-only flags
  // (+, space, 0) are ignored. This avoids a special case and matches other
  // libc implementations.

  auto errno_name = try_get_errno_name(error_num);
  // If there's a name available, use it.
  if (errno_name.has_value())
    return convert_string(writer, to_conv, errno_name->data());

  // Otherwise, do an int conversion.
  FormatSection<CharT> int_conv = to_conv;
  int_conv.conv_name = CharT{'d'};
  return convert_int(writer, int_conv);
}

} // namespace printf_core
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_PRINTF_CORE_STRERROR_CONVERTER_H
