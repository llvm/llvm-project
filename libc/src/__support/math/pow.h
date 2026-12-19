//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Implementation header for pow.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_POW_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_POW_H

#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"

#ifndef LIBC_MATH_POW_IMPL
#define LIBC_MATH_POW_IMPL double_eval
#endif // !LIBC_MATH_POW_IMPL

#if LIBC_MATH_IMPL_IS(LIBC_MATH_POW_IMPL, double_eval)
#ifdef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
#include "src/__support/math/pow_fast.h"
#else
#include "src/__support/math/pow_double_eval.h"
#endif // LIBC_MATH_HAS_SKIP_ACCURATE_PASS
#else
#error "Unsupported LIBC_MATH_POW_IMPL"
#endif // LIBC_MATH_IMPL_IS

namespace LIBC_NAMESPACE_DECL {
namespace math {

using LIBC_MATH_POW_IMPL::pow;

} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#undef LIBC_MATH_POW_IMPL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_POW_H
