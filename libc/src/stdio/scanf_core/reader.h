//===-- Reader definition for scanf -----------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC_STDIO_SCANF_CORE_READER_H
#define LLVM_LIBC_SRC_STDIO_SCANF_CORE_READER_H

#include "src/__support/ctype_utils.h"
#include "src/__support/macros/attributes.h" // For LIBC_INLINE
#include "src/__support/macros/config.h"

#include <stddef.h>

namespace LIBC_NAMESPACE_DECL {
namespace scanf_core {

template <typename Derived> class Reader {
  size_t cur_chars_read = 0;
  size_t cur_nonws_chars_read = 0;
  bool eof = false;

public:
  // This returns the next character from the input and advances it by one
  // character. When it hits the end of the string or file it returns '\0' to
  // signal to stop parsing; that is also what which records the end of the
  // input in `eof`.
  LIBC_INLINE char getc() {
    char c = static_cast<Derived *>(this)->getc();
    ++cur_chars_read;
    eof = c == '\0';
    if (!eof && !internal::isspace(c))
      ++cur_nonws_chars_read;
    return c;
  }

  // This moves the input back by one character, placing c into the buffer if
  // this is a file reader, else c is ignored.
  LIBC_INLINE void ungetc(int c) {
    --cur_chars_read;
    if (!eof && !internal::isspace(static_cast<char>(c)))
      --cur_nonws_chars_read;
    static_cast<Derived *>(this)->ungetc(c);
  }

  LIBC_INLINE size_t chars_read() const { return cur_chars_read; }

  // Whether the last character obtained from getc was the end-of-input signal.
  LIBC_INLINE bool reached_eof() const { return eof; }

  // The number of non-whitespace characters read so far. This is used to tell
  // an input failure apart from a matching failure: the former is reported as
  // EOF when no conversion has been performed yet.
  LIBC_INLINE size_t nonws_chars_read() const { return cur_nonws_chars_read; }
};

} // namespace scanf_core
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC_STDIO_SCANF_CORE_READER_H
