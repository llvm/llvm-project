//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Integer-only implementation of single-precision hypotf.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF_INTEGER_EVAL_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF_INTEGER_EVAL_H

#include "src/__support/FPUtil/hypot.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace integer_eval {

LIBC_ALWAYS_INLINE constexpr float hypotf(float x, float y) {
  return fputil::hypot<float>(x, y);
}

} // namespace integer_eval
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF_INTEGER_EVAL_H
