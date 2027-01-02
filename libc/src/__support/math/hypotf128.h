//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Implementation header for hypotf128.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF128_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF128_H

#include "src/__support/common.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/macros/properties/cpu_features.h"

#ifndef LIBC_MATH_HYPOTF128_IMPL
#if defined(LIBC_TARGET_CPU_HAS_SQRT_DOUBLE) && !defined(LIBC_USE_CONSTEXPR)
#define LIBC_MATH_HYPOTF128_IMPL double_eval
#elif defined(LIBC_TARGET_CPU_HAS_SQRT_FLOAT) && !defined(LIBC_USE_CONSTEXPR)
#define LIBC_MATH_HYPOTF128_IMPL float_eval
#else
#define LIBC_MATH_HYPOTF128_IMPL integer_eval
#endif // LIBC_TARGET_CPU_HAS_SQRT_* && !LIBC_USE_CONSTEXPR
#endif // !LIBC_MATH_HYPOTF128_IMPL

#if LIBC_MATH_IMPL_IS(LIBC_MATH_HYPOTF128_IMPL, integer_eval)
#include "src/__support/math/hypotf128_integer_eval.h"
#elif LIBC_MATH_IMPL_IS(LIBC_MATH_HYPOTF128_IMPL, float_eval)
#include "src/__support/math/hypotf128_float_eval.h"
#elif LIBC_MATH_IMPL_IS(LIBC_MATH_HYPOTF128_IMPL, double_eval)
#include "src/__support/math/hypotf128_double_eval.h"
#else
#error "Unsupported LIBC_MATH_HYPOTF128_IMPL"
#endif // LIBC_MATH_IMPL_IS

namespace LIBC_NAMESPACE_DECL {
namespace math {

using LIBC_MATH_HYPOTF128_IMPL::hypotf128;

} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#undef LIBC_MATH_HYPOTF128_IMPL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF128_H
