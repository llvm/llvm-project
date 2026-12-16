//===-- Implementation of perror ------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "src/stdio/perror.h"

#include "hdr/types/size_t.h"
#include "src/__support/File/file.h"
#include "src/__support/common.h"
#include "src/__support/libc_errno.h"
#include "src/__support/macros/config.h"
#include "src/stdio/perror_internal.h"
#include "src/stdio/stderr.h"

namespace LIBC_NAMESPACE_DECL {

LLVM_LIBC_FUNCTION(void, perror, (const char *str)) {
  // We need to lock the stream to ensure the newline is always appended.
  File *file = reinterpret_cast<File *>(stderr);
  File::FileLock lock(file);
  if (int write_err = internal::write_perror_message(
          str, libc_errno, [file](const char *data, size_t size) {
            return file->write_unlocked(data, size);
          }))
    libc_errno = write_err;
}

} // namespace LIBC_NAMESPACE_DECL
