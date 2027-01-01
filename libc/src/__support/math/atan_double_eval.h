//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Correctly rounded double-precision implementation of atan(x).
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_ATAN_DOUBLE_EVAL_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_ATAN_DOUBLE_EVAL_H

#include "hdr/fenv_macros.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/double_double.h"
#include "src/__support/FPUtil/except_value_utils.h"
#include "src/__support/FPUtil/multiply_add.h"
#include "src/__support/FPUtil/polyeval.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/atan2_utils.h"
#include "src/__support/math/atan_accurate_128.h"
#include "src/__support/sign.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {

namespace atan_double_internal {

// Largest |x| where 0 < |x| - |atan(x)| < ulp(x^-) / 2:
// For |x| in [2^-27, 2^-26), ulp(x^-) / 2 = 2^-80.
// Solving |x| - |atan(x)| = |x|^3 / 3 - |x|^5 / 5 + ... = 2^-80
// (near (3 * 2^-80)^(1/3)) gives:
//   |x| = 0x1.d12ed0af1a27f40a...p-27.
// Rounded down to double: 0x1.d12ed0af1a27fp-27.
LIBC_INLINE_VAR constexpr uint64_t ATAN_SMALL_BOUND = 0x3e4d'12ed'0af1'a27fULL;

// Lower bound of the main table-lookup range: 2^-7 = 1/128 (half of one 2^-6
// table step). For |x| < 2^-7, idx = 0 and no division is needed.
LIBC_INLINE_VAR constexpr uint64_t ATAN_MAIN_MIN = 0x3f80'0000'0000'0000ULL;

// Smallest |x| where |atan(x)| > PI_OVER_2.hi:
// Using atan(|x|) = pi/2 - atan(1 / |x|), |atan(x)| crosses PI_OVER_2.hi at:
//   |x| = 1 / tan(pi/2 - PI_OVER_2.hi) = 0x1.d02967c31cdb4e...p+53.
// For |x| >= ATAN_LARGE_BOUND:
//   PI_OVER_2.hi < |atan(x)| < pi/2 < PI_OVER_2.hi + ulp(PI_OVER_2.hi) / 2.
// Rounded up to double: 0x1.d02967c31cdb5p+53.
LIBC_INLINE_VAR constexpr uint64_t ATAN_LARGE_BOUND = 0x434d'0296'7c31'cdb5ULL;

// Handle inputs outside [ATAN_MAIN_MIN, ATAN_LARGE_BOUND):
// - |x| <= ATAN_SMALL_BOUND (+-0, subnormals, and small normals)
// - ATAN_SMALL_BOUND < |x| < ATAN_MAIN_MIN (direct polynomial + Ziv)
// - |x| >= ATAN_LARGE_BOUND (large normals, +-Inf, and NaN)
LIBC_COLD LIBC_NOINLINE LIBC_INLINE double atan_exceptional(double x) {
  FPBits x_bits(x);
  uint64_t x_u = x_bits.uintval();
  uint64_t x_abs = x_u & ~FPBits::SIGN_MASK;
  Sign x_sign = x_bits.sign();

  // |x| <= ATAN_SMALL_BOUND (including +-0 and subnormals):
  if (x_abs <= ATAN_SMALL_BOUND)
    return fputil::round_small_toward_zero(x);

  // ATAN_SMALL_BOUND < |x| < ATAN_MAIN_MIN:
  // Approximate atan(x) directly with ATAN2_COEFFS using a proportional Ziv
  // bound to avoid extra fallbacks near zero:
  //   atan(x) ~ x + x^3 * P(x^2)
  //   P(x^2)  ~ -1/3 + x^2/5 - x^4/7 + x^6/9
  // Error bounds for all rounding modes (FMA and non-FMA):
  //   |(atan(x) - x) / x^3 - P(x^2)| < 2^-55
  //   total error (poly + rounding)  < |x|^3 * 2^-51 < |x|^3 * 2^-50
  if (x_abs < ATAN_MAIN_MIN) {
    double x_sq = x * x;
    double x_3 = x * x_sq;
    // p ~ -1/3 + x^2/5 - x^4/7 + x^6/9
    double p = fputil::estrin_polyeval(x_sq, ATAN2_COEFFS);
    // poly ~ -x^3/3 + x^5/5 - x^7/7 + x^9/9
    double poly = x_3 * p;
    double x_abs_d = FPBits(x_abs).get_val();
    // err = |x|^3 * 2^-50 (total error < |x|^3 * 2^-51)
    double err = (x_abs_d * x_sq) * 0x1.0p-50;
    double lower = x + (poly - err);
    double upper = x + (poly + err);
    if (LIBC_LIKELY(lower == upper))
      return upper;
    return atan_accurate_128(x_abs, x_sign);
  }

  // NaN:
  if (x_abs > 0x7ff0'0000'0000'0000ULL) {
    if (x_bits.is_signaling_nan()) {
      fputil::raise_except_if_required(FE_INVALID);
      return FPBits::quiet_nan().get_val();
    }
    return x + x;
  }

  // |x| >= ATAN_LARGE_BOUND (including +-Inf):
  double pi_over_2_signed = x_sign.is_neg() ? -PI_OVER_2.hi : PI_OVER_2.hi;
  return fputil::round_result_slightly_away_from_zero(pi_over_2_signed);
}

} // namespace atan_double_internal

namespace double_eval {

// To compute atan(x), we divide it into the following cases:
// * |x| <= ATAN_SMALL_BOUND:
//     Since 0 < |x| - |atan(x)| < ulp(x^-) / 2, we return x rounded slightly
//     toward zero.
// * ATAN_SMALL_BOUND < |x| < ATAN_MAIN_MIN:
//     Directly approximate atan(x) ~ x + x^3 * P(x^2) with a proportional Ziv
//     rounding test and 128-bit fallback.
// * ATAN_MAIN_MIN <= |x| <= 1:
//     Perform range reduction mod 2^-6 = 1/64.
//     Let k = 2^-6 * idx with idx in [0, 64] approximating round(2^6 * |x|):
//       atan(x) = sign(x) * (atan(k) + atan(u))
//       u = (|x| - k) / (1 + k * |x|)
//         = (64 * |x| - idx) / (64 + idx * |x|)
//       |u| <= 2^-7
// * 1 < |x| < ATAN_LARGE_BOUND:
//     Apply the reciprocal identity atan(x) = sign(x) * (pi/2 - atan(y)) with
//     y = 1 / |x|, then reduce y mod 2^-6 = 1/64.
//     Let k = 2^-6 * idx with idx in [0, 64] approximating round(2^6 * y):
//       atan(x) = sign(x) * (pi/2 - atan(k) - atan(u))
//       u = (y - k) / (1 + k * y)
//         = (64 - idx * |x|) / (64 * |x| + idx)
//       |u| <= 7/760 < 2^-7 + 2^-9
// * |x| >= ATAN_LARGE_BOUND:
//     Since PI_OVER_2.hi < |atan(x)| < pi/2 < PI_OVER_2.hi + ulp(pi/2) / 2, we
//     return sign(x) * PI_OVER_2.hi rounded slightly away from zero.
//
// The two main ranges share one path using double-double lookup for atan(k)
// (or pi/2 - atan(k)), double-double range reduction for u, polynomial
// approximation atan(u) ~ u + u^3 * P(u^2), Ziv's rounding test, and
// atan_accurate_128 fallback.
LIBC_ALWAYS_INLINE double atan(double x) {
  using namespace atan_double_internal;
  FPBits x_bits(x);
  uint64_t x_u = x_bits.uintval();
  uint64_t x_abs = x_u & ~FPBits::SIGN_MASK;

  // Handle inputs outside [ATAN_MAIN_MIN, ATAN_LARGE_BOUND) (including +-0,
  // subnormals, +-Inf, and NaN).
  if (LIBC_UNLIKELY((x_abs - ATAN_MAIN_MIN) >=
                    (ATAN_LARGE_BOUND - ATAN_MAIN_MIN)))
    return atan_exceptional(x);

  double x_abs_d = FPBits(x_abs).get_val();
  constexpr uint64_t ONE_BITS = 0x3ff0'0000'0000'0000ULL;
  bool recip = x_abs > ONE_BITS;

  // Pre-scale |x| and 1.0 by 2^6 = 64 in parallel with index computation.
  constexpr double SCALE = 64.0;
  double x_scaled = x_abs_d * SCALE;
  double den = (x_abs_d > 1.0) ? x_abs_d : 1.0;
  double num = (x_abs_d < 1.0) ? x_abs_d : 1.0;
  double den_scaled = (x_abs_d > 1.0) ? x_scaled : SCALE;
  double num_scaled = (x_abs_d < 1.0) ? x_scaled : SCALE;

  unsigned idx = atan_index_n6</*SKIP1=*/false>(x_abs, recip);
  uint64_t x_sign_bit = x_u >> 63;
  uint64_t octant = (x_sign_bit << 1) | static_cast<uint64_t>(recip);

  double final_sign;
  DoubleDouble const_term = atan2_octant_const(octant, idx, final_sign);

  // DoubleDouble range reduction:
  //   u = u.hi + u.lo
  //     ~ final_sign * (64 * num - k * den) / (64 * den + k * num)
  double k = idx_to_double(idx);
  DoubleDouble u = atan2_range_reduction</*N_BITS=*/6>(
      den, num, den_scaled, num_scaled, final_sign, k);

  // Evaluate atan(x) ~ const_term + u.hi + u.lo + u.hi^3 * P(u.hi^2):
  double u_sq = u.hi * u.hi;
  double u_3 = u.hi * u_sq;
  // r.hi + r.lo = const_term.hi + u.hi
  // Error <= 2^-105 since const_term.hi == 0 or lsb(const_term.hi) >= 2^-51.
  DoubleDouble r = fputil::exact_add</*FAST2SUM=*/true>(const_term.hi, u.hi);
  // p ~ -1/3 + u.hi^2/5 - u.hi^4/7 + u.hi^6/9
  double p = fputil::estrin_polyeval(u_sq, ATAN2_COEFFS);
  // poly ~ u.lo - u.hi^3/3 + u.hi^5/5 - u.hi^7/7 + u.hi^9/9
  double poly = fputil::multiply_add(u_3, p, u.lo);

  // Ziv rounding test with ERR = 2^-69.
  // Error bounds for all rounding modes (FMA and non-FMA):
  //   table truncation:    < 2^-103
  //   division error:      < 2^-83   (< 2^-107 on FMA)
  //   dropped cross term:  < 2^-71   (|u.lo| * (|u.hi| + |u.lo|)^2)
  //   polynomial approx:   < 2^-78
  //   polynomial rounding: < 3 * 2^-73
  //   FastTwoSum:          <= 2^-105
  //   Ziv summation:       <= 2^-74
  // Total error < 2^-70 < 2^-69.
  // Apply +-ERR to lo_base so it runs in parallel with poly.
  constexpr double ERR = 0x1.0p-69;
  double lo_base = const_term.lo + r.lo;
  double lo_l = lo_base - ERR;
  double lo_u = lo_base + ERR;
  double lower = r.hi + (lo_l + poly);
  double upper = r.hi + (lo_u + poly);
  if (LIBC_UNLIKELY(lower != upper))
    return atan_accurate_128(x_abs, x_bits.sign());
  return upper;
}

} // namespace double_eval
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_ATAN_DOUBLE_EVAL_H
