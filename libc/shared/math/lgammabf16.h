//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Shared header for lgammabf16.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SHARED_MATH_LGAMMABF16_H
#define LLVM_LIBC_SHARED_MATH_LGAMMABF16_H

#include "src/__support/macros/config.h"
#include "src/__support/math/lgammabf16.h"

namespace LIBC_NAMESPACE_DECL {
namespace shared {

using math::lgammabf16;

} // namespace shared
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SHARED_MATH_LGAMMABF16_H
