//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Pointer converter for printf.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_PRINTF_CORE_PTR_CONVERTER_H
#define LLVM_LIBC_SRC___SUPPORT_PRINTF_CORE_PTR_CONVERTER_H

#include "src/__support/macros/config.h"
#include "src/__support/printf_core/core_structs.h"
#include "src/__support/printf_core/int_converter.h"
#include "src/__support/printf_core/string_converter.h"
#include "src/__support/printf_core/writer.h"

namespace LIBC_NAMESPACE_DECL {
namespace printf_core {

template <OverflowMode mode, typename CharT>
LIBC_INLINE int convert_pointer(Writer<mode, CharT> *writer,
                                const FormatOptions &options, const void *ptr) {
  if (ptr == nullptr) {
    constexpr char NULLPTR_STR[] = "(nullptr)";
    return convert_string(writer, options, NULLPTR_STR);
  }
  FormatSection<CharT> int_conv = {};
  static_cast<FormatOptions &>(int_conv) = options;
  int_conv.has_conv = true;
  int_conv.conv_name = CharT{'x'};
  int_conv.flags =
      static_cast<FormatFlags>(options.flags | FormatFlags::ALTERNATE_FORM);
  int_conv.length_modifier = LengthModifier::t;
  int_conv.conv_val_raw = reinterpret_cast<uintptr_t>(ptr);
  return convert_int(writer, int_conv);
}

} // namespace printf_core
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_PRINTF_CORE_PTR_CONVERTER_H
