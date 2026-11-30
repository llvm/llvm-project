//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the implementation for single-precision SIMD tanh.
///
//===----------------------------------------------------------------------===//
#ifndef LLVM_LIBC_SRC___SUPPORT_MATHVEC_TANHF_H
#define LLVM_LIBC_SRC___SUPPORT_MATHVEC_TANHF_H

#include "src/__support/CPP/simd.h"
#define LIBC_MATH_HAS_NO_ERRNO
#define LIBC_MATH_HAS_NO_EXCEPT
#define LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
#include "src/__support/math/tanhf.h"

namespace LIBC_NAMESPACE_DECL {

namespace mathvec {

template <size_t N>
LIBC_INLINE cpp::simd<float, N> tanhf(cpp::simd<float, N> x) {
  using Double = cpp::simd<double, N>;
  using UInt = cpp::simd<uint32_t, N>;
  const UInt abs_bits = cpp::bit_cast<UInt>(x) & 0x7fff'ffffU;
  const auto fast = (abs_bits >= 0x3280'0001U) & (abs_bits <= 0x3da0'0000U);
  if (!cpp::all_of(fast))
    return cpp::map(x, [](float a) { return math::tanhf(a); });

  const Double xd = cpp::simd_cast<double>(x);

  // Match the scalar small-input polynomial and its evaluation order.
  const Double x2 = xd * xd;
  const Double x4 = x2 * x2;
  const Double c0 = x2 * -0x1.5555555555555p-2;
  const Double c1 = cpp::multiply_add(x2, Double(-0x1.ba1ba1ba1ba1cp-5),
                                      Double(0x1.1111111111111p-3));
  const Double c2 = cpp::multiply_add(x2, Double(-0x1.226e355e6c23dp-7),
                                      Double(0x1.664f4882c10fap-6));
  const Double p = cpp::multiply_add(x4, cpp::multiply_add(x4, c2, c1), c0);

  return cpp::simd_cast<float>(cpp::multiply_add(xd, p, xd));
}

} // namespace mathvec

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATHVEC_TANHF_H
