//===-- Internal implementation header of vfprintf --------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_PRINTF_CORE_VFPRINTF_INTERNAL_H
#define LLVM_LIBC_SRC___SUPPORT_PRINTF_CORE_VFPRINTF_INTERNAL_H

#include "hdr/errno_macros.h"
#include "hdr/types/wchar_t.h"
#include "hdr/wchar_macros.h"
#include "src/__support/CPP/string_view.h"
#include "src/__support/CPP/type_traits.h"
#include "src/__support/File/file.h"
#include "src/__support/arg_list.h"
#include "src/__support/error_or.h"
#include "src/__support/macros/attributes.h" // For LIBC_INLINE
#include "src/__support/macros/config.h"
#include "src/__support/printf_core/core_structs.h"
#include "src/__support/printf_core/printf_main.h"
#include "src/__support/printf_core/writer.h"

#include "hdr/types/FILE.h"

namespace LIBC_NAMESPACE_DECL {

namespace internal {
#ifndef LIBC_COPT_STDIO_USE_SYSTEM_FILE
LIBC_INLINE int ferror_unlocked(FILE *f) {
  return reinterpret_cast<LIBC_NAMESPACE::File *>(f)->error_unlocked();
}

LIBC_INLINE void flockfile(FILE *f) {
  reinterpret_cast<LIBC_NAMESPACE::File *>(f)->lock();
}

LIBC_INLINE void funlockfile(FILE *f) {
  reinterpret_cast<LIBC_NAMESPACE::File *>(f)->unlock();
}

LIBC_INLINE FileIOResult fwrite_unlocked(const void *ptr, size_t size,
                                         size_t nmemb, FILE *f) {
  return reinterpret_cast<LIBC_NAMESPACE::File *>(f)->write_unlocked(
      ptr, size * nmemb);
}

LIBC_INLINE FileIOResult fwrite_unlocked(const wchar_t *ptr, size_t,
                                         size_t nmemb, FILE *f) {
  return reinterpret_cast<LIBC_NAMESPACE::File *>(f)->write_unlocked(ptr,
                                                                     nmemb);
}

LIBC_INLINE bool make_stream_wide(FILE *f) {
  auto *file = reinterpret_cast<File *>(f);
  if (file->try_set_orientation_unlocked(File::Orientation::WIDE) ==
      File::Orientation::WIDE)
    return true;

  file->set_error_unlocked();
  return false;
}
#else  // defined(LIBC_COPT_STDIO_USE_SYSTEM_FILE)
LIBC_INLINE int ferror_unlocked(::FILE *f) { return ::ferror_unlocked(f); }

LIBC_INLINE void flockfile(::FILE *f) { ::flockfile(f); }

LIBC_INLINE void funlockfile(::FILE *f) { ::funlockfile(f); }

LIBC_INLINE FileIOResult fwrite_unlocked(const void *ptr, size_t size,
                                         size_t nmemb, ::FILE *f) {
  // Need to use system errno in this case, as system write will set this errno
  // which we need to propagate back into our code. fwrite only modifies errno
  // if there was an error, and errno may have previously been nonzero. Only
  // return errno if there was an error.
  size_t members_written = ::fwrite_unlocked(ptr, size, nmemb, f);
  return {members_written, members_written == nmemb ? 0 : errno};
}

LIBC_INLINE FileIOResult fwrite_unlocked(const wchar_t *ptr, size_t,
                                         size_t nmemb, ::FILE *f) {
  // System fputwc sets system errno, which may differ from libc_errno
  // when running overlay unit tests.
  int saved_errno = errno;
  errno = 0;

  size_t written = 0;
  while (written < nmemb) {
    if (::fputwc(ptr[written], f) == WEOF)
      break;

    ++written;
  }

  int write_errno = written == nmemb ? 0 : errno;
  errno = saved_errno;

  return {written, write_errno};
}

LIBC_INLINE bool make_stream_wide(::FILE *f) { return ::fwide(f, 1) > 0; }
#endif // LIBC_COPT_STDIO_USE_SYSTEM_FILE
} // namespace internal

namespace printf_core {

template <typename CharT>
LIBC_INLINE int file_write_hook(cpp::basic_string_view<CharT> new_str,
                                void *fp) {
  auto *target_file = reinterpret_cast<::FILE *>(fp);

  auto write_result = internal::fwrite_unlocked(new_str.data(), sizeof(CharT),
                                                new_str.size(), target_file);

  if (write_result.has_error())
    return -write_result.error;

  if (write_result.value != new_str.size())
    return FILE_WRITE_ERROR;

  // Preserve the existing narrow-character error handling.
  if constexpr (cpp::is_same_v<CharT, char>) {
    if (internal::ferror_unlocked(target_file))
      return FILE_WRITE_ERROR;
  }

  return WRITE_OK;
}

template <typename CharT>
LIBC_INLINE ErrorOr<size_t> vfprintf_internal(::FILE *__restrict stream,
                                              const CharT *__restrict format,
                                              internal::ArgList &args) {
  constexpr size_t BUFF_SIZE = 1024 / sizeof(CharT);
  CharT buffer[BUFF_SIZE];

  Writer writer = make_writer(
      buffer, BUFF_SIZE,
      &overflow_write_flush_to_sink<CharT, file_write_hook<CharT>>, stream);

  internal::flockfile(stream);

  if constexpr (cpp::is_same_v<CharT, wchar_t>) {
    // Establish wide orientation even when the format is empty.
    if (!internal::make_stream_wide(stream)) {
      internal::funlockfile(stream);
      return Error(EINVAL);
    }
  }

  auto retval = printf_main(&writer, format, args);

  if (!retval.has_value()) {
    internal::funlockfile(stream);
    return retval;
  }

  int flushval =
      writer.get_write_buffer().template flush_to_sink<file_write_hook<CharT>>(
          stream);

  if (flushval != WRITE_OK)
    retval = Error(-flushval);

  internal::funlockfile(stream);

  return retval;
}

} // namespace printf_core
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_PRINTF_CORE_VFPRINTF_INTERNAL_H
