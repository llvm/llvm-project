//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Integer-only implementation of exp10(x).
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_EXP10_INTEGER_EVAL_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_EXP10_INTEGER_EVAL_H

#include "hdr/fenv_macros.h"
#include "src/__support/CPP/bit.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/frac128.h"
#include "src/__support/frac64.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/exp2_integer_eval.h" // ?
#include "src/__support/math/exp2_integer_utils.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace static_rounding {

LIBC_ALWAYS_INLINE double exp10(double x, [[maybe_unused]] int rounding) {
  return 0.0;
}

} // namespace static_rounding

namespace integer_eval {

LIBC_ALWAYS_INLINE double exp10(double x) {
  return static_rounding::exp10(x, FE_TONEAREST);
}

} // namespace integer_eval

} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_EXP10_INTEGER_EVAL_H
