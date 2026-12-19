//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Implementation header for exp10.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_EXP10_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_EXP10_H

#include "src/__support/common.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/macros/properties/cpu_features.h"

#ifndef LIBC_MATH_EXP10_IMPL

#if !defined(LIBC_TARGET_CPU_HAS_FPU_DOUBLE) &&                                \
    defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY) &&                        \
    defined(LIBC_MATH_HAS_NO_EXCEPT) && defined(LIBC_MATH_HAS_NO_ERRNO)
#define LIBC_MATH_EXP10_IMPL integer_eval
#else // targets that'd better run double_eval
#define LIBC_MATH_EXP10_IMPL double_eval
#endif // integer_eval checks

#endif // !LIBC_MATH_EXP10_IMPL

#if LIBC_MATH_IMPL_IS(LIBC_MATH_EXP10_IMPL, double_eval)
#include "src/__support/math/exp10_double_eval.h"
#elif LIBC_MATH_IMPL_IS(LIBC_MATH_EXP10_IMPL, integer_eval)
#include "src/__support/math/exp10_integer_eval.h"
#else
#error "Unsupported LIBC_MATH_EXP10_IMPL"
#endif // LIBC_MATH_IMPL_IS

namespace LIBC_NAMESPACE_DECL {
namespace math {

using LIBC_MATH_EXP10_IMPL::exp10;

} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#undef LIBC_MATH_EXP10_IMPL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_EXP10_H
