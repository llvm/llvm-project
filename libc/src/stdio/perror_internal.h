//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Internal helper for formatting and writing perror messages.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC_STDIO_PERROR_INTERNAL_H
#define LLVM_LIBC_SRC_STDIO_PERROR_INTERNAL_H

#include "src/__support/CPP/string_view.h"
#include "src/__support/File/file_io_result.h"
#include "src/__support/StringUtil/error_to_string.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"

namespace LIBC_NAMESPACE_DECL {
namespace internal {

/// Writes the formatted perror message for \p err_num with optional \p prefix
/// using \p write_fn(const char *, size_t) -> FileIOResult, stopping on the
/// first error or short write. Returns the error code from a failed write, or 0
/// if no error was reported.
template <typename WriteFn>
LIBC_INLINE int write_perror_message(const char *prefix, int err_num,
                                     WriteFn &&write_fn) {
  cpp::string_view prefix_view = prefix ? prefix : "";
  const cpp::string_view chunks[] = {
      prefix_view,
      prefix_view.empty() ? "" : ": ",
      get_error_string(err_num),
      "\n",
  };

  for (cpp::string_view chunk : chunks) {
    if (chunk.empty())
      continue;
    FileIOResult result = write_fn(chunk.data(), chunk.size());
    if (result.has_error() || result.value != chunk.size())
      return result.error;
  }
  return 0;
}

} // namespace internal
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC_STDIO_PERROR_INTERNAL_H
