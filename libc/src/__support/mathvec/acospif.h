//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the implementation for single-precision SIMD acospi.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATHVEC_ACOSPIF_H
#define LLVM_LIBC_SRC___SUPPORT_MATHVEC_ACOSPIF_H

#include "src/__support/CPP/simd.h"

#if !defined(LIBC_MATH_HAS_NO_ERRNO) || !defined(LIBC_MATH_HAS_NO_EXCEPT) ||   \
    !defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY)
#error "mathvec option macros must be defined on the command line"
#endif

#include "src/__support/math/acospif.h"

namespace LIBC_NAMESPACE_DECL {

namespace mathvec {

template <size_t N>
LIBC_INLINE cpp::simd<float, N> acospif(cpp::simd<float, N> x) {
#if __has_builtin(__builtin_elementwise_sqrt) &&                               \
    defined(LIBC_TARGET_CPU_HAS_FPU_DOUBLE)
  using D = cpp::simd<double, N>;
  const auto bits = cpp::bit_cast<cpp::simd<uint32_t, N>>(x);
  const auto mag = bits & 0x7fff'ffffU;
#if defined(LIBC_TARGET_CPU_HAS_SSE2) && !defined(LIBC_TARGET_CPU_HAS_FMA_FLOAT)
  if (cpp::all_of(mag >= 0x7fc0'0000U))
    return x;
#endif
  // For |x| <= 2^-25, |asin(x)/pi| < 2^-26, the nearer midpoint at 0.5.
  const auto tiny = mag <= 0x3300'0000U;
  if (cpp::all_of(tiny))
    return 0.5f;
  if (cpp::all_of(mag == 0x3f80'0000U))
    return bits == 0xbf80'0000U ? 1.0f : 0.0f;

  const auto invalid = mag > 0x3f80'0000U;
  const D a = cpp::simd_cast<double, float, N>((tiny | invalid) ? 0.0f : x);
  const D z = cpp::abs(a);
  // acos(z)/pi = sqrt(1-z) P(z), where P(z) = sqrt(2)/pi *
  // asin(sqrt(u))/sqrt(u), u=(1-z)/2. This removes the split at z=1/2.
  // To generate P, expand sum(b[k] u^k, k=0..64), with
  // b[k]=binom(2k,k)/(4^k*(2k+1)), in T_j(2z-1). The coefficient
  // of T_j in u^k is (-1)^j*(2-[j=0])*binom(2k,k-j)/8^k.
  // Keep j<=10, convert to powers of z, scale by sqrt(2)/pi and
  // round to binary64. The sum of absolute discarded coefficients
  // before scaling is <5.64e-11, including the series tail <=2^-64.
  constexpr double C[] = {
      0x1.ffffffff905f4p-2,   -0x1.17cc19bdcd3cdp-4, 0x1.d066ac8d9168ap-6,
      -0x1.08d29eba60aacp-6,  0x1.5e15d644017d3p-7,  -0x1.eff459454c426p-8,
      0x1.5c277f0b7dd30p-8,   -0x1.b2ad0b5ae2cd7p-9, 0x1.a5044beed6066p-10,
      -0x1.09eb59fd9501ap-11, 0x1.3d85d7582dde1p-14};
  const D z2 = z * z;
  const D z4 = z2 * z2;
  const D p0 = cpp::multiply_add(z2, cpp::multiply_add(z, D(C[3]), D(C[2])),
                                 cpp::multiply_add(z, D(C[1]), D(C[0])));
  const D p1 = cpp::multiply_add(z2, cpp::multiply_add(z, D(C[7]), D(C[6])),
                                 cpp::multiply_add(z, D(C[5]), D(C[4])));
  const D p2 =
      cpp::multiply_add(z2, D(C[10]), cpp::multiply_add(z, D(C[9]), D(C[8])));
  const D y = __builtin_elementwise_sqrt(1.0 - z) *
              cpp::multiply_add(z4, cpp::multiply_add(z4, p2, p1), p0);
  const D r = a < 0.0 ? 1.0 - y : y;
  auto ret = cpp::simd_cast<float, double, N>(r);
  // The absolute P error is <2.55e-11 including coefficient and
  // evaluation rounding (sum |C[i]| < 1). Since P >= sqrt(2)/pi
  // and the reflected result is >= 1/2, relative error in nonzero
  // r is <2^-33. Repair within 2^20 binary64 ulps of a binary32
  // midpoint (low 29 fraction bits equal to 2^28).
  const auto mant = cpp::simd_cast<uint32_t, uint64_t, N>(
      cpp::bit_cast<cpp::simd<uint64_t, N>>(r));
  const auto uncertain =
      ((mant - (1U << 28) + (1U << 20)) & 0x1fff'ffffU) <= (2U << 20);
  const auto repair = uncertain & (mag < 0x3f80'0000U);
  if (cpp::any_of(repair))
    for (size_t i = 0; i < N; ++i)
      if (repair[i])
        ret[i] = math::acospif(x[i]);
  // Preserve quiet NaNs; domain errors and signaling NaNs use the scalar
  // default.
  const auto nan =
      mag >= 0x7fc0'0000U ? x : fputil::FPBits<float>::quiet_nan().get_val();
  return invalid ? nan : ret;
#else
  return cpp::map(x, [](float a) { return math::acospif(a); });
#endif
}

} // namespace mathvec

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATHVEC_ACOSPIF_H
