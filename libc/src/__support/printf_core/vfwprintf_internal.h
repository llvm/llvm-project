//===-- Internal implementation header of vfwprintf ------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_PRINTF_CORE_VFWPRINTF_INTERNAL_H
#define LLVM_LIBC_SRC___SUPPORT_PRINTF_CORE_VFWPRINTF_INTERNAL_H

#include "hdr/types/FILE.h"
#include "hdr/types/wchar_t.h"
#include "src/__support/CPP/string_view.h"
#include "src/__support/File/file.h"
#include "src/__support/arg_list.h"
#include "src/__support/error_or.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/printf_core/core_structs.h"
#include "src/__support/printf_core/printf_main.h"
#include "src/__support/printf_core/writer.h"

namespace LIBC_NAMESPACE_DECL {
namespace printf_core {

LIBC_INLINE int wide_file_write_hook(cpp::basic_string_view<wchar_t> new_str,
                                     void *fp) {
  auto *file = reinterpret_cast<File *>(fp);

  auto write_result = file->write_unlocked(new_str.data(), new_str.size());

  if (write_result.has_error())
    return -write_result.error;

  if (write_result.value != new_str.size())
    return FILE_WRITE_ERROR;

  return WRITE_OK;
}

LIBC_INLINE ErrorOr<size_t> vfwprintf_internal(::FILE *__restrict stream,
                                               const wchar_t *__restrict format,
                                               internal::ArgList &args) {
  constexpr size_t BUFF_SIZE = 256;
  wchar_t buffer[BUFF_SIZE];

  auto *file = reinterpret_cast<File *>(stream);

  Writer writer = make_writer(
      buffer, BUFF_SIZE,
      &overflow_write_flush_to_sink<wchar_t, wide_file_write_hook>, stream);

  File::FileLock lock(file);

  // Establish wide orientation even when the format is empty.
  auto orientation_result = file->write_unlocked(buffer, 0);

  if (orientation_result.has_error())
    return Error(orientation_result.error);

  auto retval = printf_main(&writer, format, args);

  if (!retval.has_value())
    return retval;

  int flushval =
      writer.get_write_buffer().flush_to_sink<wide_file_write_hook>(stream);

  if (flushval != WRITE_OK)
    return Error(-flushval);

  return retval;
}

} // namespace printf_core
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_PRINTF_CORE_VFWPRINTF_INTERNAL_H
