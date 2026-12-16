//===-- Starting point for scanf --------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC_STDIO_SCANF_CORE_SCANF_MAIN_H
#define LLVM_LIBC_SRC_STDIO_SCANF_CORE_SCANF_MAIN_H

#include "src/__support/arg_list.h"
#include "src/__support/macros/config.h"
#include "src/stdio/scanf_core/converter.h"
#include "src/stdio/scanf_core/core_structs.h"
#include "src/stdio/scanf_core/parser.h"
#include "src/stdio/scanf_core/reader.h"

#include "hdr/stdio_macros.h" // For EOF
#include <stddef.h>

namespace LIBC_NAMESPACE_DECL {
namespace scanf_core {

template <typename T>
int scanf_main(Reader<T> *reader, const char *__restrict str,
               internal::ArgList &args) {
  Parser<internal::ArgList> parser(str, args);
  int ret_val = READ_OK;
  int assignments = 0;
  bool first_conversion_completed = false;
  for (FormatSection cur_section = parser.get_next_section();
       !cur_section.raw_string.empty() && ret_val == READ_OK;
       cur_section = parser.get_next_section()) {
    if (cur_section.has_conv) {
      ret_val = convert(reader, cur_section);
      if (ret_val == READ_OK) {
        // Suppressed conversions still count as completing the first
        // conversion; %n and %% are not conversions.
        if (cur_section.conv_name != 'n' && cur_section.conv_name != '%')
          first_conversion_completed = true;
        // %n, %% and suppressed assignments do not count toward the result.
        if (cur_section.conv_name != 'n' &&
            (cur_section.flags & FormatFlags::NO_WRITE) == 0)
          ++assignments;
      }
    } else {
      ret_val = raw_match(reader, cur_section.raw_string);
    }
  }

  if (ret_val == INPUT_FAILURE && !first_conversion_completed)
    return EOF;

  return assignments;
}

} // namespace scanf_core
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC_STDIO_SCANF_CORE_SCANF_MAIN_H
