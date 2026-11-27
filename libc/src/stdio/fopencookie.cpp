//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Implementation of fopencookie.
///
//===----------------------------------------------------------------------===//

#include "src/stdio/fopencookie.h"

#include "hdr/errno_macros.h"
#include "hdr/func/free.h"
#include "hdr/stdint_proxy.h"
#include "hdr/stdio_macros.h"
#include "hdr/types/FILE.h"
#include "hdr/types/cookie_io_functions_t.h"
#include "hdr/types/off_t.h"
#include "hdr/types/ssize_t.h"
#include "src/__support/CPP/new.h"
#include "src/__support/File/file.h"
#include "src/__support/File/file_mode.h"
#include "src/__support/File/platform_file.h"
#include "src/__support/alloc-checker.h"
#include "src/__support/common.h"
#include "src/__support/libc_errno.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/null_check.h"

namespace LIBC_NAMESPACE_DECL {
namespace {

// Adapts off_t to the offset pointer type expected by cookie_seek_function_t
// (which may be a 64-bit type even when off_t is 32-bit in overlay builds).
template <typename OffsetT>
static ErrorOr<off_t> invoke_cookie_seek(int (*seek_fn)(void *, OffsetT *, int),
                                         void *cookie, off_t offset,
                                         int whence) {
  OffsetT cookie_offset = static_cast<OffsetT>(offset);
  if (seek_fn(cookie, &cookie_offset, whence) == 0)
    return static_cast<off_t>(cookie_offset);
  return Error(EIO);
}

class CookieFile final : public CustomFile {
  void *cookie;
  cookie_io_functions_t ops;

  static FileIOResult cookie_write(File *f, const void *data, size_t size) {
    auto *cf = static_cast<CookieFile *>(f);
    if (cf->ops.write == nullptr)
      return size;
    size_t total = 0;
    const auto *bytes = reinterpret_cast<const char *>(data);
    while (total < size) {
      ssize_t result = cf->ops.write(cf->cookie, bytes + total, size - total);
      if (result <= 0 || static_cast<size_t>(result) > size - total)
        return {total, EIO};
      total += static_cast<size_t>(result);
    }
    return total;
  }

  static FileIOResult cookie_read(File *f, void *data, size_t size) {
    auto *cf = static_cast<CookieFile *>(f);
    if (cf->ops.read == nullptr)
      return 0;
    ssize_t result =
        cf->ops.read(cf->cookie, reinterpret_cast<char *>(data), size);
    if (result < 0 || static_cast<size_t>(result) > size)
      return {0, EIO};
    return static_cast<size_t>(result);
  }

  static ErrorOr<off_t> cookie_seek(File *f, off_t offset, int whence) {
    auto *cf = static_cast<CookieFile *>(f);
    if (cf->ops.seek == nullptr)
      return Error(ESPIPE);
    return invoke_cookie_seek(cf->ops.seek, cf->cookie, offset, whence);
  }

  static int cookie_close(File *f) {
    auto *cf = static_cast<CookieFile *>(f);
    int retval = cf->ops.close != nullptr ? cf->ops.close(cf->cookie) : 0;
    return retval == 0 ? 0 : EIO;
  }

  static void cookie_destroy(File *f) { delete static_cast<CookieFile *>(f); }

  static constexpr File::Ops COOKIE_FILE_OPS{&cookie_write, &cookie_read,
                                             &cookie_seek, &cookie_close,
                                             &cookie_destroy};

public:
  CookieFile(void *c, cookie_io_functions_t cops, uint8_t *buffer,
             size_t buffer_size, int buffer_mode, bool owned, FileMode mode)
      : CustomFile(&COOKIE_FILE_OPS, buffer, buffer_size, buffer_mode, owned,
                   mode),
        cookie(c), ops(cops) {}
};

} // namespace

LLVM_LIBC_FUNCTION(::FILE *, fopencookie,
                   (void *cookie, const char *mode,
                    cookie_io_functions_t ops)) {
  LIBC_CRASH_ON_NULLPTR(mode);

  const FileMode file_mode(mode);
  if (!file_mode.is_valid()) {
    libc_errno = EINVAL;
    return nullptr;
  }

  uint8_t *buffer;
  {
    AllocChecker ac;
    buffer = new (ac) uint8_t[File::DEFAULT_BUFFER_SIZE];
    if (!ac) {
      libc_errno = ENOMEM;
      return nullptr;
    }
  }
  AllocChecker ac;
  auto *file =
      new (ac) CookieFile(cookie, ops, buffer, File::DEFAULT_BUFFER_SIZE,
                          _IOFBF, /*owned=*/true, file_mode);
  if (!ac) {
    // Use free instead of delete[] to avoid a GCC 12 ICE in the waccess pass.
    free(buffer);
    libc_errno = ENOMEM;
    return nullptr;
  }
  File::add_file(file);
  return reinterpret_cast<::FILE *>(file);
}

} // namespace LIBC_NAMESPACE_DECL
