//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Internal descriptors for wide-character transformations.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_WCTYPE_WCTRANS_IMPL_H
#define LLVM_LIBC_SRC___SUPPORT_WCTYPE_WCTRANS_IMPL_H

#include "hdr/types/wctrans_t.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"

namespace LIBC_NAMESPACE_DECL {
namespace internal {

LIBC_INLINE_VAR constexpr wctrans_t WCTRANS_INVALID = 0;
LIBC_INLINE_VAR constexpr wctrans_t WCTRANS_TOLOWER = 1;
LIBC_INLINE_VAR constexpr wctrans_t WCTRANS_TOUPPER = 2;

} // namespace internal
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_WCTYPE_WCTRANS_IMPL_H
