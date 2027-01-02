//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Implementation header for erf.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_ERF_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_ERF_H

#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"

// clang-format off
#ifndef LIBC_MATH_ERF_IMPL
#  ifdef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
#    ifdef LIBC_MATH_HAS_SMALL_TABLES
#      define LIBC_MATH_ERF_IMPL double_eval_small
#    else
#      define LIBC_MATH_ERF_IMPL double_eval_fast
#    endif // LIBC_MATH_HAS_SMALL_TABLES
#  else
#    define LIBC_MATH_ERF_IMPL double_eval
#  endif // LIBC_MATH_HAS_SKIP_ACCURATE_PASS
#endif // !LIBC_MATH_ERF_IMPL
// clang-format on

#if LIBC_MATH_IMPL_IS(LIBC_MATH_ERF_IMPL, double_eval_small)
#include "src/__support/math/erf_double_eval_small.h"
#elif LIBC_MATH_IMPL_IS(LIBC_MATH_ERF_IMPL, double_eval_fast)
#include "src/__support/math/erf_double_eval_fast.h"
#elif LIBC_MATH_IMPL_IS(LIBC_MATH_ERF_IMPL, double_eval)
#include "src/__support/math/erf_double_eval.h"
#else
#error "Unsupported LIBC_MATH_ERF_IMPL"
#endif // LIBC_MATH_IMPL_IS

namespace LIBC_NAMESPACE_DECL {
namespace math {

using LIBC_MATH_ERF_IMPL::erf;

} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#undef LIBC_MATH_ERF_IMPL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_ERF_H
