//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Internal helper for writing perror message chunks to stderr.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC_STDIO_PERROR_INTERNAL_H
#define LLVM_LIBC_SRC_STDIO_PERROR_INTERNAL_H

#include "src/__support/CPP/span.h"
#include "src/__support/CPP/string_view.h"
#include "src/__support/macros/config.h"

namespace LIBC_NAMESPACE_DECL {
namespace internal {

/// Writes non-empty \p chunks to stderr, stopping on the first error or short
/// write. Returns the error code from a failed write, or 0 otherwise.
int write_perror(cpp::span<const cpp::string_view> chunks);

} // namespace internal
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC_STDIO_PERROR_INTERNAL_H
