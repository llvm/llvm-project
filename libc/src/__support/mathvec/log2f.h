//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the implementation for single-precision SIMD log2.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATHVEC_LOG2F_H
#define LLVM_LIBC_SRC___SUPPORT_MATHVEC_LOG2F_H

#include "src/__support/CPP/simd.h"

#if !defined(LIBC_MATH_HAS_NO_ERRNO) || !defined(LIBC_MATH_HAS_NO_EXCEPT) ||   \
    !defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY)
#error "mathvec option macros must be defined on the command line"
#endif

#include "src/__support/math/log2f.h"
#include "src/__support/mathvec/log_range_reduction.h"

namespace LIBC_NAMESPACE_DECL {

namespace mathvec {

template <size_t N>
LIBC_INLINE cpp::simd<float, N> log2f(cpp::simd<float, N> x) {
  using D = cpp::simd<double, N>;
  using namespace math::double_eval::log2f_internal;
  if (cpp::all_of(cpp::bit_cast<cpp::simd<uint32_t, N>>(x) == 0x3f80'0000U))
    return 0.0f;
  return eval_reduced_log(x, [](const D &v, const D &m, auto index) {
    D base = m + cpp::gather<D>(true, index, common_constants_internal::LOG2_R);
    D p0 = cpp::multiply_add(v, D(COEFFS[0]), base);
    D p1 = cpp::multiply_add(v, D(COEFFS[2]), D(COEFFS[1]));
    D p2 = cpp::multiply_add(v, D(COEFFS[4]), D(COEFFS[3]));
    D vv = v * v;
    return cpp::simd_cast<float>(
        cpp::multiply_add(vv, cpp::multiply_add(vv, p2, p1), p0));
  });
}

} // namespace mathvec

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATHVEC_LOG2F_H
