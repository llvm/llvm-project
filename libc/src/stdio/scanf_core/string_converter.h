//===-- String type specifier converters for scanf --------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC_STDIO_SCANF_CORE_STRING_CONVERTER_H
#define LLVM_LIBC_SRC_STDIO_SCANF_CORE_STRING_CONVERTER_H

#include "hdr/func/free.h"
#include "hdr/func/realloc.h"
#include "src/__support/CPP/algorithm.h"
#include "src/__support/CPP/limits.h"
#include "src/__support/ctype_utils.h"
#include "src/__support/macros/config.h"
#include "src/stdio/scanf_core/core_structs.h"
#include "src/stdio/scanf_core/reader.h"

#include <stddef.h>

namespace LIBC_NAMESPACE_DECL {
namespace scanf_core {

template <typename T>
int convert_string(Reader<T> *reader, const FormatSection &to_conv) {
  // %s "Matches a sequence of non-white-space characters"

  // %c "Matches a sequence of characters of exactly the number specified by the
  // field width (1 if no field width is present in the directive)"

  // %[ "Matches a nonempty sequence of characters from a set of expected
  // characters (the scanset)."
  size_t max_width = 0;
  if (to_conv.max_width > 0) {
    max_width = to_conv.max_width;
  } else {
    if (to_conv.conv_name == 'c') {
      max_width = 1;
    } else {
      max_width = cpp::numeric_limits<size_t>::max();
    }
  }

  const bool no_write = (to_conv.flags & NO_WRITE) != 0;
  const bool allocate = !no_write && (to_conv.flags & ALLOCATE) != 0;
  const bool null_terminate = to_conv.conv_name != 'c';
  constexpr size_t INIT_BUFFER_SIZE = 64;
  size_t max_needed = max_width;
  if (null_terminate && max_needed < cpp::numeric_limits<size_t>::max())
    ++max_needed;

  char *output =
      allocate ? nullptr : reinterpret_cast<char *>(to_conv.output_ptr);
  size_t capacity = 0;

  char cur_char = reader->getc();
  size_t i = 0;
  for (; i < max_width && cur_char != '\0'; ++i) {
    // If this is %s and we've hit a space, or if this is %[] and we've found
    // something not in the scanset.
    if ((to_conv.conv_name == 's' && internal::isspace(cur_char)) ||
        (to_conv.conv_name == '[' && !to_conv.scan_set.test(cur_char))) {
      break;
    }
    // if the NO_WRITE flag is not set, write to the output.
    if (!no_write) {
      if (allocate) {
        // TODO: Add seek or lookahead support to Reader so an exact size can
        // be allocated once, if supported, instead of using a growth strategy.
        const size_t needed = null_terminate ? 2 : 1;
        if (capacity - i < needed) {
          if (i > cpp::numeric_limits<size_t>::max() - needed) {
            ::free(output);
            *reinterpret_cast<char **>(to_conv.output_ptr) = nullptr;
            reader->ungetc(cur_char);
            return ALLOCATION_FAILURE;
          }
          size_t new_capacity =
              capacity == 0
                  ? cpp::min(INIT_BUFFER_SIZE, max_needed)
                  : (capacity > max_needed / 2 ? max_needed : capacity * 2);
          char *new_output =
              static_cast<char *>(::realloc(output, new_capacity));
          if (new_output == nullptr) {
            ::free(output);
            *reinterpret_cast<char **>(to_conv.output_ptr) = nullptr;
            reader->ungetc(cur_char);
            return ALLOCATION_FAILURE;
          }
          output = new_output;
          capacity = new_capacity;
        }
      }
      output[i] = cur_char;
    }
    cur_char = reader->getc();
  }

  // We always read one more character than will be used, so we have to put the
  // last one back.
  reader->ungetc(cur_char);

  if (allocate) {
    if (i == 0)
      return MATCHING_FAILURE;
    if (null_terminate)
      output[i] = '\0';
    const size_t final_size = i + (null_terminate ? 1 : 0);
    if (final_size < capacity) {
      if (char *shrunk = static_cast<char *>(::realloc(output, final_size)))
        output = shrunk;
    }
    *reinterpret_cast<char **>(to_conv.output_ptr) = output;
    return READ_OK;
  }

  // If this is %s or %[]
  if (null_terminate && !no_write) {
    // Always null terminate the string. This may cause a write to the
    // (max_width + 1) byte, which is correct. The max width describes the max
    // number of characters read from the input string, and doesn't necessarily
    // correspond to the output.
    output[i] = '\0';
  }

  if (i == 0)
    return MATCHING_FAILURE;
  return READ_OK;
}

} // namespace scanf_core
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC_STDIO_SCANF_CORE_STRING_CONVERTER_H
