//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// String converter for printf.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_PRINTF_CORE_STRING_CONVERTER_H
#define LLVM_LIBC_SRC___SUPPORT_PRINTF_CORE_STRING_CONVERTER_H

#ifndef LIBC_COPT_PRINTF_DISABLE_WIDE
#include "hdr/types/char32_t.h"
#include "hdr/types/char8_t.h"
#include "src/__support/wchar/mbstate.h"
#include "src/__support/wchar/string_converter.h"
#endif // LIBC_COPT_PRINTF_DISABLE_WIDE

#include "src/__support/CPP/type_traits.h"
#include "src/__support/macros/config.h"
#include "src/__support/printf_core/converter_utils.h"
#include "src/__support/printf_core/core_structs.h"
#include "src/__support/printf_core/writer.h"
#include "src/string/string_utils.h" // string_length

#include <stddef.h>

namespace LIBC_NAMESPACE_DECL {
namespace printf_core {

template <OverflowMode mode>
LIBC_INLINE int write_char_string_as_chars(Writer<mode, char> *writer,
                                           const FormatOptions &options,
                                           const char *str_ptr) {
  size_t string_len = 0;

#ifndef LIBC_COPT_PRINTF_NO_NULLPTR_CHECKS
  if (str_ptr == nullptr) {
    str_ptr = "(null)";
  }
#endif // LIBC_COPT_PRINTF_NO_NULLPTR_CHECKS

  // If a precision is specified, it doesn't have to be null-terminated.
  if (options.precision >= 0) {
    while (string_len < static_cast<size_t>(options.precision) &&
           str_ptr[string_len] != '\0')
      string_len++;
  } else {
    string_len = internal::string_length(str_ptr);
  }

  size_t padding_spaces = options.min_width > static_cast<int>(string_len)
                              ? options.min_width - string_len
                              : 0;

  // If the padding is on the left side, write the spaces first.
  if (padding_spaces > 0 &&
      (options.flags & FormatFlags::LEFT_JUSTIFIED) == 0) {
    RET_IF_RESULT_NEGATIVE(writer->write(' ', padding_spaces));
  }

  RET_IF_RESULT_NEGATIVE(writer->write({(str_ptr), string_len}));

  // If the padding is on the right side, write the spaces last.
  if (padding_spaces > 0 &&
      (options.flags & FormatFlags::LEFT_JUSTIFIED) != 0) {
    RET_IF_RESULT_NEGATIVE(writer->write(' ', padding_spaces));
  }
  return WRITE_OK;
}

#ifndef LIBC_COPT_PRINTF_DISABLE_WIDE
template <OverflowMode mode>
LIBC_INLINE int write_wchar_string_as_chars(Writer<mode, char> *writer,
                                            const FormatOptions &options,
                                            const char32_t *wstr_ptr) {
  size_t string_len = 0;
  size_t precision =
      options.precision < 0 ? SIZE_MAX : static_cast<size_t>(options.precision);

#ifndef LIBC_COPT_PRINTF_NO_NULLPTR_CHECKS
  if (wstr_ptr == nullptr) {
    wstr_ptr = U"(null)";
  }
#endif // LIBC_COPT_PRINTF_NO_NULLPTR_CHECKS

  internal::mbstate mbstate;

  internal::StringConverter<char32_t> length_counter(wstr_ptr, &mbstate,
                                                     precision);

  for (auto converted = length_counter.pop<char8_t>();
       converted.has_value() && converted.value() != '\0';
       converted = length_counter.pop<char8_t>()) {
    ++string_len;
  }

  size_t padding_spaces = options.min_width > static_cast<int>(string_len)
                              ? options.min_width - string_len
                              : 0;

  // If the padding is on the left side, write the spaces first.
  if (padding_spaces > 0 &&
      (options.flags & FormatFlags::LEFT_JUSTIFIED) == 0) {
    RET_IF_RESULT_NEGATIVE(writer->write(' ', padding_spaces));
  }

  mbstate = internal::mbstate();
  internal::StringConverter<char32_t> out_conv(wstr_ptr, &mbstate, precision);

  for (auto converted = out_conv.pop<char8_t>();
       converted.has_value() && converted.value() != '\0';
       converted = out_conv.pop<char8_t>()) {
    RET_IF_RESULT_NEGATIVE(writer->write(static_cast<char>(converted.value())));
  }

  // If the padding is on the right side, write the spaces last.
  if (padding_spaces > 0 &&
      (options.flags & FormatFlags::LEFT_JUSTIFIED) != 0) {
    RET_IF_RESULT_NEGATIVE(writer->write(' ', padding_spaces));
  }

  return WRITE_OK;
}

template <OverflowMode mode>
LIBC_INLINE int write_char_string_as_wchars(Writer<mode, wchar_t> *writer,
                                            const FormatOptions &options,
                                            const char8_t *str_ptr) {

#if !defined(LIBC_COPT_PRINTF_NO_NULLPTR_CHECKS)
  if (str_ptr == nullptr)
    str_ptr = reinterpret_cast<const char8_t *>(u8"(null)");
#endif // !LIBC_COPT_PRINTF_NO_NULLPTR_CHECKS

  size_t precision =
      options.precision < 0 ? SIZE_MAX : static_cast<size_t>(options.precision);

  size_t converted_string_len = 0;
  {
    internal::mbstate mbstate;
    internal::StringConverter<char8_t> length_counter(str_ptr, &mbstate,
                                                      precision);
    for (auto converted = length_counter.pop<wchar_t>();
         converted.has_value() && converted.value() != L'\0';
         converted = length_counter.pop<wchar_t>()) {
      ++converted_string_len;
    }
  }

  size_t padding_spaces =
      options.min_width > static_cast<int>(converted_string_len)
          ? options.min_width - converted_string_len
          : 0;

  // If the padding is on the left side, write the spaces first.
  if (padding_spaces > 0 &&
      (options.flags & FormatFlags::LEFT_JUSTIFIED) == 0) {
    RET_IF_RESULT_NEGATIVE(writer->write(L' ', padding_spaces));
  }

  {
    internal::mbstate mbstate;
    internal::StringConverter<char8_t> out_conv(str_ptr, &mbstate, precision);
    for (size_t i = 0; i < converted_string_len; ++i) {
      RET_IF_RESULT_NEGATIVE(writer->write(*out_conv.pop<wchar_t>()));
    }
  }

  // If the padding is on the right side, write the spaces last.
  if (padding_spaces > 0 &&
      (options.flags & FormatFlags::LEFT_JUSTIFIED) != 0) {
    RET_IF_RESULT_NEGATIVE(writer->write(L' ', padding_spaces));
  }
  return WRITE_OK;
}

template <OverflowMode mode>
LIBC_INLINE int write_wchar_string_as_wchars(Writer<mode, wchar_t> *writer,
                                             const FormatOptions &options,
                                             const wchar_t *wstr_ptr) {
  size_t precision =
      options.precision < 0 ? SIZE_MAX : static_cast<size_t>(options.precision);

#ifndef LIBC_COPT_PRINTF_NO_NULLPTR_CHECKS
  if (wstr_ptr == nullptr)
    wstr_ptr = L"(null)";
#endif // LIBC_COPT_PRINTF_NO_NULLPTR_CHECKS

  size_t string_len = 0;
  while (string_len < precision && wstr_ptr[string_len] != L'\0') {
    ++string_len;
  }

  size_t padding_spaces = options.min_width > static_cast<int>(string_len)
                              ? options.min_width - string_len
                              : 0;

  // If the padding is on the left side, write the spaces first.
  if (padding_spaces > 0 &&
      (options.flags & FormatFlags::LEFT_JUSTIFIED) == 0) {
    RET_IF_RESULT_NEGATIVE(writer->write(L' ', padding_spaces));
  }

  RET_IF_RESULT_NEGATIVE(writer->write({wstr_ptr, string_len}));

  // If the padding is on the right side, write the spaces last.
  if (padding_spaces > 0 &&
      (options.flags & FormatFlags::LEFT_JUSTIFIED) != 0) {
    RET_IF_RESULT_NEGATIVE(writer->write(L' ', padding_spaces));
  }

  return WRITE_OK;
}

#endif // !LIBC_COPT_PRINTF_DISABLE_WIDE

template <OverflowMode mode, typename CharT>
LIBC_INLINE int convert_string(Writer<mode, CharT> *writer,
                               const FormatOptions &options,
                               const void *str_ptr) {
#if defined(LIBC_COPT_PRINTF_DISABLE_WIDE)
  static_assert(cpp::is_same_v<CharT, char>, "wchar_t not supported.");
  return write_char_string_as_chars(writer, options,
                                    static_cast<const char *>(str_ptr));
#else  // LIBC_COPT_PRINTF_DISABLE_WIDE
  if constexpr (cpp::is_same_v<CharT, char>) {
    if (options.length_modifier == LengthModifier::l)
      return write_wchar_string_as_chars(
          writer, options, static_cast<const char32_t *>(str_ptr));
    return write_char_string_as_chars(writer, options,
                                      static_cast<const char *>(str_ptr));
  } else {
    static_assert(cpp::is_same_v<CharT, wchar_t>);
    if (options.length_modifier == LengthModifier::l)
      return write_wchar_string_as_wchars(
          writer, options, static_cast<const wchar_t *>(str_ptr));
    return write_char_string_as_wchars(writer, options,
                                       static_cast<const char8_t *>(str_ptr));
  }
#endif // LIBC_COPT_PRINTF_DISABLE_WIDE
}

} // namespace printf_core
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_PRINTF_CORE_STRING_CONVERTER_H
