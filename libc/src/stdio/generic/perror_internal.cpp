//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Generic implementation of the internal perror write helper.
///
//===----------------------------------------------------------------------===//

#include "src/stdio/perror_internal.h"

#include "src/__support/CPP/span.h"
#include "src/__support/CPP/string_view.h"
#include "src/__support/File/file.h"
#include "src/__support/File/file_io_result.h"
#include "src/__support/macros/config.h"
#include "src/stdio/stderr.h"

namespace LIBC_NAMESPACE_DECL {
namespace internal {

int write_perror(cpp::span<const cpp::string_view> chunks) {
  File *file = reinterpret_cast<File *>(stderr);
  // Lock the stream across all chunks so output does not interleave.
  File::FileLock lock(file);
  for (cpp::string_view chunk : chunks) {
    if (chunk.empty())
      continue;
    FileIOResult result = file->write_unlocked(chunk.data(), chunk.size());
    if (result.has_error() || result.value != chunk.size())
      return result.error;
  }
  return 0;
}

} // namespace internal
} // namespace LIBC_NAMESPACE_DECL
