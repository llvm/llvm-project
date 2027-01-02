//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the implementation for single-precision SIMD sinpi.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATHVEC_SINPIF_H
#define LLVM_LIBC_SRC___SUPPORT_MATHVEC_SINPIF_H

#include "src/__support/CPP/simd.h"

#if !defined(LIBC_MATH_HAS_NO_ERRNO) || !defined(LIBC_MATH_HAS_NO_EXCEPT) ||   \
    !defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY)
#error "mathvec option macros must be defined on the command line"
#endif

#include "src/__support/math/sinpif.h"

namespace LIBC_NAMESPACE_DECL {

namespace mathvec {

template <size_t N>
LIBC_INLINE cpp::simd<float, N> sinpif(cpp::simd<float, N> x) {
#if defined(LIBC_TARGET_CPU_HAS_NEAREST_INT)
  using D = cpp::simd<double, N>;
  using U = cpp::simd<uint32_t, N>;
  using math::sincosf_utils_internal::SIN_K_PI_OVER_32;
  const U bits = cpp::bit_cast<U>(x);
  const U mag = bits & 0x7fff'ffffU;
  const auto repair = (mag <= 0x3d80'0000U) | (mag >= 0x7f80'0000U);
  using F = cpp::simd<float, N>;
  const U sign = bits & 0x8000'0000U;
  if (cpp::all_of(mag < 0x0080'0000U)) {
    if (cpp::all_of(mag == 0))
      return x;
    // Scale by 2^149 to avoid denormal arithmetic. At 2^24 units
    // the binary32 spacing doubles and the stored exponent advances.
    const D m = cpp::simd_cast<double>(cpp::simd_cast<int32_t>(mag));
    const D z = m * 0x1.921fb54442d18p+1;
    const auto high = z >= 0x1p24;
    const D scaled = high ? z * 0.5 + 0x1p23 : z;
    const auto n = cpp::simd_cast<int32_t>(scaled + 0.5);
    return cpp::bit_cast<F>(cpp::simd_cast<uint32_t>(n) | sign);
  }
  if (cpp::all_of((mag >= 0x4b00'0000U) & (mag < 0x7f80'0000U)))
    return cpp::bit_cast<F>(sign);
  if (cpp::all_of(mag >= 0x7fc0'0000U))
    return x;
  if (cpp::all_of(mag <= 0x3d80'0000U)) {
    const D a = cpp::simd_cast<double>(x);
    const D t = a * a;
    D p =
        cpp::multiply_add(t, D(0x1.501ec4497cb7dp-4), D(-0x1.32d2c0b62d41cp-1));
    p = cpp::multiply_add(t, p, D(0x1.466bc675e116ap1));
    p = cpp::multiply_add(t, p, D(-0x1.4abbce625bbf2p2));
    p = cpp::multiply_add(t, p, D(0x1.921fb54442d18p1));
    return cpp::simd_cast<float>(
        a * (cpp::abs(a) < double(cpp::bit_cast<float>(0x33cd'01d7U))
                 ? D(0x1.921fb54442d18p1)
                 : p));
  }
  // Mixed special lanes: dispatch once instead of reducing every lane
  // and then recomputing part of the vector with the scalar implementation.
  if (cpp::any_of(repair))
    return cpp::map(x, [](float a) { return math::sinpif(a); });
  // Every finite binary32 with magnitude >= 2^23 is integral.
  const auto a = (mag >= 0x4b00'0000U) ? 0.0f : x;
  const auto t = a * 32.0f;
  const auto kf = cpp::roundeven(t);
  const auto k = cpp::simd_cast<int32_t, float, N>(kf);
  const D y = cpp::simd_cast<double, float, N>(t - kf);
  const D u = y * y;
  // Same reduced sine and cosine polynomials as sincosf_poly_eval.
  const D sp =
      cpp::multiply_add(u, D(-0x1.32c3a619d4a7ep-36), D(0x1.466bc624f2776p-24));
  const D sy = y * cpp::multiply_add(
                       u, cpp::multiply_add(u, sp, D(-0x1.4abbce625abb1p-13)),
                       D(0x1.921fb54442d18p-4));
  const auto ck = cpp::gather<D>(true, (k + 16) & 63, SIN_K_PI_OVER_32);
  const auto sk = cpp::gather<D>(true, k & 63, SIN_K_PI_OVER_32);
  const D cp =
      cpp::multiply_add(u, D(-0x1.55cc84bd942p-30), D(0x1.03c1f070c2e27p-18));
  const D cm1 = u * cpp::multiply_add(u, cp, D(-0x1.3bd3cc9be430bp-8));
  const D v = cpp::multiply_add(sy, ck, cpp::multiply_add(cm1, sk, sk));
  auto ret = cpp::simd_cast<float, double, N>(v);
  const auto zero = cpp::bit_cast<cpp::simd<float, N>>(bits & 0x8000'0000U);
  ret = (((k & 31) == 0) & (t == kf)) ? zero : ret;
  return ret;
#else
  return cpp::map(x, [](float a) { return math::sinpif(a); });
#endif
}

} // namespace mathvec

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATHVEC_SINPIF_H
