//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Integer-only implementation of double-precision hypot.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_HYPOT_INTEGER_EVAL_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_HYPOT_INTEGER_EVAL_H

#include "src/__support/FPUtil/hypot.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace integer_eval {

LIBC_ALWAYS_INLINE constexpr double hypot(double x, double y) {
  return fputil::hypot<double>(x, y);
}

} // namespace integer_eval
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_HYPOT_INTEGER_EVAL_H
