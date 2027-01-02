//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the implementation for single-precision SIMD atan.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATHVEC_ATANF_H
#define LLVM_LIBC_SRC___SUPPORT_MATHVEC_ATANF_H

#include "src/__support/CPP/simd.h"

#if !defined(LIBC_MATH_HAS_NO_ERRNO) || !defined(LIBC_MATH_HAS_NO_EXCEPT) ||   \
    !defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY)
#error "mathvec option macros must be defined on the command line"
#endif

#include "src/__support/math/atanf.h"

namespace LIBC_NAMESPACE_DECL {

namespace mathvec {

template <size_t N>
LIBC_INLINE cpp::simd<float, N> atanf(cpp::simd<float, N> x) {
#if defined(LIBC_MATH_HAS_SKIP_ACCURATE_PASS) &&                               \
    defined(LIBC_MATH_HAS_INTERMEDIATE_COMP_IN_FLOAT)
  return cpp::map(x, [](float a) { return math::atanf(a); });
#else
  using U = cpp::simd<uint32_t, N>;
  using F = cpp::simd<float, N>;
  // Keep each widened vector within the input register width.
  constexpr size_t M = N / 2;
  using Half = cpp::simd<float, M>;
  using D = cpp::simd<double, M>;
  const auto evaluate_half = [](Half magnitude) {
    const D a = cpp::simd_cast<double, float, M>(magnitude);

    // Reduce about 0, pi/4 or pi/2 with one division.
    const auto small = a < 0x1.a827999fcef32p-2;
    const auto large = a > 0x1.3504f333f9de6p+1;
    const D num = small ? a : (large ? -1.0 : a - 1.0);
    const D den = small ? 1.0 : (large ? a : a + 1.0);
    const D r = num / den;
    const D pi_over_4 = 0x1.921fb54442d18p-1;
    const D base = small ? 0.0 : (large ? 2.0 * pi_over_4 : pi_over_4);

    // Approximate atan(r) by r * P(r^2), with tan(pi/8)^2 < 11/64.
    // Coefficients in ascending order, rounded to binary64. Generate
    // with mpmath at mp.dps = 80, reversing the output of
    // chebyfit(lambda t: atan(sqrt(t))/sqrt(t), [0, mpf(11)/64], 10).
    // Fix P(0) to 1 to preserve rounding near zero.
    const D c0 = 1.0;
    const D c1 = -0x1.555555555056fp-2;
    const D c2 = 0x1.999999921468cp-3;
    const D c3 = -0x1.249246f053753p-3;
    const D c4 = 0x1.c71bc9156eac7p-4;
    const D c5 = -0x1.744e84c9b4c35p-4;
    const D c6 = 0x1.3a4dae11b2f88p-4;
    const D c7 = -0x1.0a75009dd4064p-4;
    const D c8 = 0x1.9b71ab43375c1p-5;
    const D c9 = -0x1.9e47db8210ebfp-6;

    const D t = r * r;
    const D u = t * t;
    const D v = u * u;
    const D p0 = cpp::multiply_add(t, c1, c0);
    const D p1 = cpp::multiply_add(t, c3, c2);
    const D p2 = cpp::multiply_add(t, c5, c4);
    const D p3 = cpp::multiply_add(t, c7, c6);
    const D p4 = cpp::multiply_add(t, c9, c8);
    const D q0 = cpp::multiply_add(u, p1, p0);
    const D q1 = cpp::multiply_add(u, p3, p2);
    const D p = cpp::multiply_add(v, cpp::multiply_add(v, p4, q1), q0);
    const D y = cpp::multiply_add(r, p, base);
    return cpp::simd_cast<float, double, M>(y);
  };

  const auto evaluate = [&](F magnitude) {
    auto halves = cpp::split<M, M>(magnitude);
    return cpp::concat(evaluate_half(cpp::get<0>(halves)),
                       evaluate_half(cpp::get<1>(halves)));
  };

  const U bits = cpp::bit_cast<U>(x);
  const U ax = bits & 0x7fff'ffffU;

  // For |x| < 2^-12, |atan(x) - x| < |x|^3/3 < 0.5 ulp(x) for
  // nonzero x. Preserve zeros and subnormals without FP conversions.
  constexpr uint32_t TINY = 0x3980'0000U;
  constexpr uint32_t HUGE_INPUT = 0x4b80'0000U; // 2^24
  const auto active = (ax - TINY) < (HUGE_INPUT - TINY);

  const U sign = bits & 0x8000'0000U;
  if (cpp::all_of(active))
    return cpp::copysign(evaluate(cpp::bit_cast<F>(ax)), x);

  if (cpp::all_of(ax < TINY))
    return x;

  // For x >= 2^24, pi/2 - atan(x) < 2^-24. Only the two floats
  // bracketing pi/2 are possible. The tangent of their midpoint
  // (0x1.921fb5p0) lies between 62919772 and 62919776.
  const U rounded = (ax >= 0x4c70'0518U) ? 0x3fc9'0fdbU : 0x3fc9'0fdaU;
  const U special =
      (ax > 0x7f80'0000U) ? (ax | 0x0040'0000U) : ((ax < TINY) ? ax : rounded);
  if (cpp::none_of(active))
    return cpp::bit_cast<F>(special | sign);

  // Mask before widening. Even one tiny input or tiny reciprocal can
  // make r^8 or its products subnormal in a mixed vector.
  const U safe = active ? ax : 0U;
  const F y = evaluate(cpp::bit_cast<F>(safe));
  const U result = cpp::bit_cast<U>(y);
  return cpp::bit_cast<F>((active ? result : special) | sign);
#endif
}

template <> LIBC_INLINE cpp::simd<float, 1> atanf(cpp::simd<float, 1> x) {
  return math::atanf(x[0]);
}

} // namespace mathvec

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATHVEC_ATANF_H
