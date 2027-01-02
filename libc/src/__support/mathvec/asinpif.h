//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the implementation for single-precision SIMD asinpi.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATHVEC_ASINPIF_H
#define LLVM_LIBC_SRC___SUPPORT_MATHVEC_ASINPIF_H

#include "src/__support/CPP/simd.h"

#if !defined(LIBC_MATH_HAS_NO_ERRNO) || !defined(LIBC_MATH_HAS_NO_EXCEPT) ||   \
    !defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY)
#error "mathvec option macros must be defined on the command line"
#endif

#include "src/__support/math/asinpif.h"

namespace LIBC_NAMESPACE_DECL {

namespace mathvec {

template <size_t N>
LIBC_INLINE cpp::simd<float, N> asinpif(cpp::simd<float, N> x) {
#if __has_builtin(__builtin_elementwise_sqrt) &&                               \
    defined(LIBC_TARGET_CPU_HAS_FPU_DOUBLE)
  using D = cpp::simd<double, N>;
  using U = cpp::simd<uint32_t, N>;
  using F = cpp::simd<float, N>;
  const U bits = cpp::bit_cast<U>(x);
  const U mag = bits & 0x7fff'ffffU;
#if (defined(LIBC_TARGET_CPU_HAS_SSE2) &&                                      \
     !defined(LIBC_TARGET_CPU_HAS_FMA_FLOAT)) ||                               \
    (defined(LIBC_TARGET_CPU_HAS_AVX2) &&                                      \
     defined(LIBC_TARGET_CPU_HAS_FMA_DOUBLE))
  if (cpp::all_of(mag >= 0x7fc0'0000U))
    return x;
#endif
  if (cpp::all_of((mag == 0) | (mag == 0x3f80'0000U)))
    return cpp::bit_cast<F>(bits & 0xbf00'0000U);
  if (cpp::all_of(mag <= 0x3f00'0000U)) {
    const D t = cpp::simd_cast<double, float, N>(x);
    const D u = t * t;
    const D q =
        cpp::map(u, [](double v) { return asin_internal::asinpi_eval(v); });
    return cpp::simd_cast<float, double, N>(
        t * cpp::multiply_add(u, q, D(asin_internal::ASINPIF_COEFFS[0])));
  }
  const auto invalid = mag > 0x3f80'0000U;
  const D a =
      cpp::simd_cast<double, float, N>(cpp::bit_cast<F>(invalid ? 0U : mag));
  const auto outer = a > 0.5;
  const D u = outer ? 0.5 * (1.0 - a) : a * a;
  // Approximate asin(sqrt(u))/(pi*sqrt(u)) on [0,1/4]. Project the
  // first 33 asin series terms onto T_j(8u-1), j <= 7. The coefficient
  // of T_j in u^k is (2-[j=0])*binom(2k,k-j)/16^k. Multiply by
  // binom(2k,k)/(4^k*(2k+1)), sum over k, convert to powers and divide
  // by pi. The omitted Chebyshev coefficients and series tail sum to
  // <1.65e-11 before scaling. All coefficients below are binary64.
  const D p0 =
      cpp::multiply_add(u, D(0x1.b2995fbbf1ddap-5), D(0x1.45f306dc88327p-2));
  const D p1 =
      cpp::multiply_add(u, D(0x1.d1d69b474e7dfp-7), D(0x1.8722d38ad39cep-6));
  const D p2 =
      cpp::multiply_add(u, D(0x1.0181ce5389cc5p-7), D(0x1.39ea2332c3531p-7));
  const D p3 =
      cpp::multiply_add(u, D(0x1.6bbeeaa3aeeefp-7), D(0x1.303a7a7d15bdfp-9));
  const D v = u * u;
  const D p = cpp::multiply_add(v * v, cpp::multiply_add(v, p3, p2),
                                cpp::multiply_add(v, p1, p0));
  const D scale = outer ? -2.0 * __builtin_elementwise_sqrt(u) : a;
  const D bias = outer ? 0.5 : 0.0;
  // At |x| <= 2^-28 the scalar polynomial rounds to c0 in binary64.
  const D r = cpp::multiply_add(
      scale, a <= 0x1p-28 ? asin_internal::ASINPIF_COEFFS[0] : p, bias);
  auto ret = cpp::copysign(cpp::simd_cast<float, double, N>(r), x);
  // Relative error <2^-33: in the outer region r >= 1/6 and
  // |scale| <= 1. Guard 2^20 binary64 ulps around a binary32 midpoint.
  const U low = cpp::simd_cast<uint32_t, uint64_t, N>(
      cpp::bit_cast<cpp::simd<uint64_t, N>>(r));
  const auto repair =
      (mag > 0x3180'0000U) &
      (((low - (1U << 28) + (1U << 20)) & 0x1fff'ffffU) <= (2U << 20));
  if (cpp::any_of(repair))
    for (size_t i = 0; i < N; ++i)
      if (repair[i])
        ret[i] = math::asinpif(x[i]);
  const F nan =
      mag >= 0x7fc0'0000U ? x : fputil::FPBits<float>::quiet_nan().get_val();
  return invalid ? nan : ret;
#else
  return cpp::map(x, [](float a) { return math::asinpif(a); });
#endif
}

} // namespace mathvec

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATHVEC_ASINPIF_H
