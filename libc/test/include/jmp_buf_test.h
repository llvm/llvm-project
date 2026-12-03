//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Helper declarations for jmp_buf layout tests.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_TEST_INCLUDE_JMP_BUF_TEST_H
#define LLVM_LIBC_TEST_INCLUDE_JMP_BUF_TEST_H

#include "include/llvm-libc-types/size_t.h"
#include "src/__support/macros/config.h"

namespace LIBC_NAMESPACE_DECL {

struct JmpBufLayout {
  size_t jmp_buf_size;
  size_t jmp_buf_align;
  size_t sigjmp_buf_size;
  size_t sigjmp_buf_align;
  size_t sigmask_offset;
  bool has_sigmask;
};

JmpBufLayout get_nofp_jmp_buf_layout();

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_TEST_INCLUDE_JMP_BUF_TEST_H
