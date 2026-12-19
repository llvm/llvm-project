//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the implementation for single-precision SIMD sinh.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATHVEC_SINHF_H
#define LLVM_LIBC_SRC___SUPPORT_MATHVEC_SINHF_H

#include "sinhfcoshf_utils.h"

namespace LIBC_NAMESPACE_DECL {

namespace mathvec {

#if defined(__SSE2__) && !defined(__AVX__)
namespace sinhf_internal {

LIBC_INLINE double scale(int k) {
  const uint64_t high = static_cast<uint64_t>(k >> ExpBase::MID_BITS) << 52;
  return cpp::bit_cast<double>(
      static_cast<uint64_t>(ExpBase::EXP_2_MID[k & ExpBase::MID_MASK]) + high);
}

template <size_t N>
LIBC_INLINE cpp::simd<float, N> evaluate_bounded(cpp::simd<float, N> input) {
  using D = cpp::simd<double, N>;
  const D x = cpp::simd_cast<double>(input);
  D kd, p, m;
  // On SSE, scalar table lookup avoids lowering vector gathers.
  for (size_t i = 0; i < N; ++i) {
    const double lane = x[i];
#ifdef LIBC_TARGET_CPU_HAS_NEAREST_INT
    const int k =
        static_cast<int>(fputil::nearest_integer(ExpBase::LOG2_B * lane));
#else
    const int k = static_cast<int>(
        fputil::multiply_add(lane, ExpBase::LOG2_B, lane < 0.0 ? -0.5 : 0.5));
#endif
    kd[i] = static_cast<double>(k);
    p[i] = scale(k);
    m[i] = scale(-k);
  }
  const D dx =
      cpp::multiply_add(kd, D(ExpBase::M_LOGB_2_LO),
                        cpp::multiply_add(kd, D(ExpBase::M_LOGB_2_HI), x));
  const D dx2 = dx * dx;
  const auto &c = ExpBase::COEFFS;
  const D even = cpp::multiply_add(
      dx2, cpp::multiply_add(dx2, D(c[2] * 0.5), D(c[0] * 0.5)), D(0.5));
  const D odd = cpp::multiply_add(
      dx2, cpp::multiply_add(dx2, D(c[3] * 0.5), D(c[1] * 0.5)), D(0.5));
  return cpp::simd_cast<float>(
      cpp::multiply_add(dx * (p + m), odd, even * (p - m)));
}

} // namespace sinhf_internal
#endif

template <size_t N>
LIBC_INLINE cpp::simd<float, N> sinhf(cpp::simd<float, N> x) {
#if defined(__SSE2__) && !defined(__AVX__)
  using F = cpp::simd<float, N>;
  using U = cpp::simd<uint32_t, N>;
  const U bits = cpp::bit_cast<U>(x);
  const U abs = bits & 0x7fff'ffffU;
  constexpr uint32_t FIRST = 0x3da0'0001U;
  constexpr uint32_t LARGE = 0x42b4'0000U;
  const auto regular = (abs - FIRST) < (LARGE - FIRST);
  if (cpp::all_of(regular))
    return sinhf_internal::evaluate_bounded(x);
  const auto large = abs >= LARGE;
  auto small = (abs > 0x3280'0000U) & (abs < FIRST);
#ifndef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
  small &= abs != 0x3a12'85ffU;
#endif
  F result = x;
  if (cpp::any_of(regular)) {
    const F input = regular ? x : F(0.0f);
    result = regular ? sinhf_internal::evaluate_bounded(input) : result;
  }
  if (cpp::any_of(small))
    result =
        small ? sinhfcoshf_internal::sinh_small(small ? x : F(0.0f)) : result;
  if (cpp::any_of(large))
    result = large ? sinhfcoshf_internal::overflow_or_nan<true, N>(bits, abs)
                   : result;
  return result;
#else
  return sinhfcoshf_internal::evaluate<true>(x);
#endif
}

} // namespace mathvec

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATHVEC_SINHF_H
