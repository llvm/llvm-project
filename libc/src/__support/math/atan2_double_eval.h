//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Correctly rounded double-precision implementation of atan2(y, x).
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_ATAN2_DOUBLE_EVAL_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_ATAN2_DOUBLE_EVAL_H

#include "hdr/fenv_macros.h"
#include "src/__support/CPP/bit.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/double_double.h"
#include "src/__support/FPUtil/dyadic_float.h"
#include "src/__support/FPUtil/except_value_utils.h"
#include "src/__support/FPUtil/multiply_add.h"
#include "src/__support/FPUtil/polyeval.h"
#include "src/__support/big_int.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/atan2_accurate_256.h"
#include "src/__support/math/atan2_utils.h"
#include "src/__support/sign.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {

namespace atan_double_internal {

// Biased exponent range [ATAN2_HOT_MIN_EXP, ATAN2_HOT_MAX_EXP) for min(|x|,|y|)
// on the hot path (where exp_diff < 8):
// - Lower bound 200 (2^-823):
//     In non-FMA div<false>, p_ll = bs.lo * rs.lo can be as small as
//     2^(min_exp - 1182) when |u| >= 2^-61; min_exp >= 200 keeps p_ll >= 2^-982
//     with no spurious FE_UNDERFLOW.
// - Upper bound 0x7e8 (2^1001):
//     With exp_diff < 8, max_exp <= 0x7ee (< 2^1008), keeping den_r < 2^1015
//     and 1 / den_r.hi > 2^-1015 with no overflow or underflow.
LIBC_INLINE_VAR constexpr uint32_t ATAN2_HOT_MIN_EXP = 200u;
LIBC_INLINE_VAR constexpr uint32_t ATAN2_HOT_MAX_EXP = 0x7e8u;

// Exponent difference threshold for the asymptotic small-ratio range:
// For exp_diff >= 56, r = min(|x|, |y|) / max(|x|, |y|) < 2^-55:
// - Nonzero base constant (x < 0 or |y| > |x|):
//     0 < PI.lo - atan(r) < PI.lo < ulp(PI.hi) / 2
//     0 < PI_OVER_2.lo - atan(r)
//     PI_OVER_2.lo + atan(r) < 3 * 2^-55 + 2^-55 = 2^-53 = ulp(PI_OVER_2.hi)/2
//   so round_result_slightly_away_from_zero(sign(y) * {PI.hi, PI_OVER_2.hi})
//   is exact for all rounding modes.
// - Quadrant I/IV (x > 0, |y| < |x|):
//     0 < r - atan(r) < r^3 / 3 < 2^-111 * r,
//   while any non-exact 54-bit rounding boundary B satisfies
//     |r - B| > 2^-107 * r  (and > 2^-1128 for subnormals r >= 2^-1075),
//   so atan(r) never crosses a 54-bit boundary different from r.
LIBC_INLINE_VAR constexpr uint32_t ATAN2_ASYMP_EXP_DIFF = 56u;

// Exact rounding of atan(|y / x|) for x > 0, |y| < |x|, and exp_diff >= 56
// (|y / x| < 2^-55), given normalized 53-bit significands mx, my in
// [2^52, 2^53) and unbiased exponents ex, ey.
LIBC_COLD LIBC_NOINLINE LIBC_INLINE double
atan2_small_ratio_exact(uint64_t mx, uint64_t my, int ex, int ey, Sign y_sign) {
  int e_q = ey - ex - static_cast<int>(my < mx);

  // Deep underflow: |y / x| < 2^-1075 = min_subnormal / 2.
  if (e_q < -1075)
    return fputil::set_underflow<double>(y_sign);

  // Compute 55-bit quotient q = floor(|y / x| * 2^(54 - e_q)) in
  // [2^54, 2^55 - 1] (53 significand + round + half_round bits).
  // Since exp_diff >= 56, 0 < |y / x| - atan(|y / x|) < 2^-111 * |y / x|,
  // while any non-exact 55-bit quotient differs from |y / x| by
  // > 2^-107 * |y / x|. Hence atan(|y / x|) never crosses a 55-bit boundary
  // when rem != 0, and lies strictly below q * 2^(e_q - 54) when rem == 0.
  // DyadicFloat<64>::as<double> handles rounding in all four modes, FE_INEXACT,
  // ERANGE, and UNDERFLOW_AFTER_ROUNDING / UNDERFLOW_BEFORE_ROUNDING tininess.
  unsigned s = (my < mx) ? 55u : 54u;
  UInt<128> num = UInt<128>(my) << s;
  UInt<128> rem = *num.div(UInt<128>(mx));
  uint64_t q = num.val[0];
  uint64_t mant = rem.is_zero() ? ((q << 9) - 1ULL) : ((q << 9) | 1ULL);
  return fputil::DyadicFloat<64>(y_sign, e_q - 63, mant)
      .as<double, /*ShouldSignalExceptions=*/true>();
}

// Handle inputs outside the hot path:
// - NaN, +-0, +-Inf (DAZ-safe via FP comparisons against 0.0)
// - Subnormals and near-underflow/near-overflow inputs (FTZ-safe integer
//   normalization via countl_zero)
// - Asymptotic small ratios (exp_diff >= ATAN2_ASYMP_EXP_DIFF)
// - Small ratios (8 <= exp_diff < ATAN2_ASYMP_EXP_DIFF) and normalized main
//   range (exp_diff < 8)
LIBC_COLD LIBC_NOINLINE LIBC_INLINE double atan2_exceptional(double y,
                                                             double x) {
  FPBits x_bits(x), y_bits(y);
  uint64_t x_u = x_bits.uintval();
  uint64_t y_u = y_bits.uintval();
  uint64_t x_abs = x_u & ~FPBits::SIGN_MASK;
  uint64_t y_abs = y_u & ~FPBits::SIGN_MASK;
  bool x_neg = x_bits.is_neg();
  bool y_neg = y_bits.is_neg();
  Sign y_sign = y_bits.sign();

  // NaN:
  if (x_bits.is_nan() || y_bits.is_nan()) {
    if (x_bits.is_signaling_nan() || y_bits.is_signaling_nan()) {
      fputil::raise_except_if_required(FE_INVALID);
      return FPBits::quiet_nan().get_val();
    }
    return x + y;
  }

  // +-0 and +-Inf (compare against 0.0 in FP so DAZ flushes subnormals):
  if (y == 0.0) {
    if (!x_neg)
      return y + y;
    return fputil::round_result_slightly_away_from_zero(y_neg ? -PI.hi : PI.hi);
  }
  if (x == 0.0)
    return fputil::round_result_slightly_away_from_zero(y_neg ? -PI_OVER_2.hi
                                                              : PI_OVER_2.hi);
  if (x_bits.is_inf()) {
    if (y_bits.is_inf()) {
      double mag = x_neg ? THREE_PI_OVER_4.hi : PI_OVER_4.hi;
      return fputil::round_result_slightly_away_from_zero(y_neg ? -mag : mag);
    }
    if (!x_neg)
      return FPBits::zero(y_sign).get_val();
    return fputil::round_result_slightly_away_from_zero(y_neg ? -PI.hi : PI.hi);
  }
  if (y_bits.is_inf())
    return fputil::round_result_slightly_away_from_zero(y_neg ? -PI_OVER_2.hi
                                                              : PI_OVER_2.hi);

  // Normalize finite nonzero inputs in integer arithmetic (FTZ-safe).
  auto normalize = [](uint64_t bits, int &exp_out) -> uint64_t {
    uint32_t raw_exp = static_cast<uint32_t>(bits >> FPBits::FRACTION_LEN);
    uint64_t mant = bits & FPBits::FRACTION_MASK;
    if (LIBC_UNLIKELY(raw_exp == 0u)) {
      int lz = cpp::countl_zero(mant) - 11; // in [1, 52]
      exp_out = 1 - FPBits::EXP_BIAS - lz;
      return mant << static_cast<unsigned>(lz);
    }
    exp_out = static_cast<int>(raw_exp) - FPBits::EXP_BIAS;
    return mant | (1ULL << FPBits::FRACTION_LEN);
  };

  int ex, ey;
  uint64_t mx = normalize(x_abs, ex);
  uint64_t my = normalize(y_abs, ey);

  bool recip = (ex < ey) || (ex == ey && mx < my);
  int max_e = recip ? ey : ex;
  int min_e = recip ? ex : ey;
  uint64_t max_m = recip ? my : mx;
  uint64_t min_m = recip ? mx : my;
  unsigned exp_diff = static_cast<unsigned>(max_e - min_e);

  // Asymptotic small ratio: exp_diff >= ATAN2_ASYMP_EXP_DIFF (|min/max| <
  // 2^-55).
  if (exp_diff >= ATAN2_ASYMP_EXP_DIFF) {
    if (!x_neg && !recip)
      return atan2_small_ratio_exact(mx, my, ex, ey, y_sign);
    double base_mag = recip ? PI_OVER_2.hi : PI.hi;
    return fputil::round_result_slightly_away_from_zero(y_neg ? -base_mag
                                                              : base_mag);
  }

  // Reconstruct normalized operands with max_d in [1, 2) and min_d in
  // [2^-exp_diff, 2^(-exp_diff + 1)) (exp_diff < 56).
  uint64_t max_norm_u = FPBits::create_value(Sign::POS, FPBits::EXP_BIAS,
                                             max_m & FPBits::FRACTION_MASK)
                            .uintval();
  uint64_t min_norm_u =
      FPBits::create_value(Sign::POS, FPBits::EXP_BIAS - exp_diff,
                           min_m & FPBits::FRACTION_MASK)
          .uintval();
  double max_d = FPBits(max_norm_u).get_val();
  double min_d = FPBits(min_norm_u).get_val();
  uint64_t octant = ((x_u >> 61) & 4ULL) | ((y_u >> 62) & 2ULL) |
                    static_cast<uint64_t>(recip);

  // Small ratios: 8 <= exp_diff < ATAN2_ASYMP_EXP_DIFF (idx = 0, |u| < 2^-7).
  if (exp_diff >= 8u) {
    double final_sign = CONST_ADJ[octant].final_sign;
    DoubleDouble const_term = CONST_ADJ[octant].adj;
    // u = u.hi + u.lo ~ final_sign * min_d / max_d
    DoubleDouble u = fputil::div</*ACCURATE=*/false>(min_d * final_sign,
                                                     DoubleDouble{0.0, max_d});
    double u_sq = u.hi * u.hi;
    double u_3 = u.hi * u_sq;
    // p ~ -1/3 + u.hi^2/5 - u.hi^4/7 + u.hi^6/9
    double p = fputil::estrin_polyeval(u_sq, ATAN2_COEFFS);
    // poly ~ u.lo - u.hi^3/3 + u.hi^5/5 - u.hi^7/7 + u.hi^9/9
    double poly = fputil::multiply_add(u_3, p, u.lo);

    if (!x_neg && !recip) {
      // const_term == 0: relative Ziv test with ERR_REL = 2^-63.
      // Relative error bounds for all rounding modes (FMA and non-FMA):
      //   division error:      < 2^-77
      //   dropped cross term:  < 3 * 2^-66
      //   polynomial approx:   < 2^-69
      //   polynomial rounding: < 2^-65
      //   Ziv summation:       < 2^-66
      // Total relative error < 2^-63.
      double u_abs = FPBits(u.hi).abs().get_val();
      double err = u_abs * 0x1.0p-63;
      double lower = u.hi + (poly - err);
      double upper = u.hi + (poly + err);
      if (LIBC_LIKELY(lower == upper))
        return upper;
    } else {
      // const_term in {+-PI, +-PI_OVER_2}, |u| < 2^-7: absolute ERR = 2^-69.
      DoubleDouble r =
          fputil::exact_add</*FAST2SUM=*/true>(const_term.hi, u.hi);
      constexpr double ERR = 0x1.0p-69;
      double lo_base = const_term.lo + r.lo;
      double lo_l = lo_base - ERR;
      double lo_u = lo_base + ERR;
      double lower = r.hi + (lo_l + poly);
      double upper = r.hi + (lo_u + poly);
      if (LIBC_LIKELY(lower == upper))
        return upper;
    }
    return atan2_accurate(max_m, min_m, exp_diff, x_neg, recip, y_sign);
  }

  // Normalized main range (exp_diff < 8) for subnormals or extreme exponents.
  constexpr double SCALE = 64.0;
  unsigned idx = atan2_index_n6(max_norm_u, min_norm_u, exp_diff);
  double final_sign;
  DoubleDouble const_term = atan2_octant_const(octant, idx, final_sign);
  double k = idx_to_double(idx);
  DoubleDouble u = atan2_range_reduction</*N_BITS=*/6>(
      max_d, min_d, max_d * SCALE, min_d * SCALE, final_sign, k);

  double u_sq = u.hi * u.hi;
  double u_3 = u.hi * u_sq;
  DoubleDouble r = fputil::exact_add</*FAST2SUM=*/true>(const_term.hi, u.hi);
  double p = fputil::estrin_polyeval(u_sq, ATAN2_COEFFS);
  double poly = fputil::multiply_add(u_3, p, u.lo);

  constexpr double ERR = 0x1.0p-69;
  double lo_base = const_term.lo + r.lo;
  double lo_l = lo_base - ERR;
  double lo_u = lo_base + ERR;
  double lower = r.hi + (lo_l + poly);
  double upper = r.hi + (lo_u + poly);
  if (LIBC_LIKELY(lower == upper))
    return upper;
  return atan2_accurate(max_m, min_m, exp_diff, x_neg, recip, y_sign);
}

} // namespace atan_double_internal

namespace double_eval {

// To compute atan2(y, x), we reduce to the octant angle via:
//   atan2(y, x) = sign(y) * atan(|y| / |x|)             if x >= 0, |y| <= |x|
//               = sign(y) * (pi/2 - atan(|x| / |y|))    if x >= 0, |y| >  |x|
//               = sign(y) * (pi - atan(|y| / |x|))      if x <  0, |y| <= |x|
//               = sign(y) * (pi/2 + atan(|x| / |y|))    if x <  0, |y| >  |x|
//
// Let:
//   num = min(|x|, |y|)
//   den = max(|x|, |y|)
//   exp_diff = exp(den) - exp(num)
// We divide finite nonzero inputs into the following cases:
// * exp_diff >= ATAN2_ASYMP_EXP_DIFF (num / den < 2^-55):
//     For x < 0 or |y| > |x|, return sign(y) * {PI.hi, PI_OVER_2.hi} rounded
//     slightly away from zero. For x > 0 and |y| < |x|, compute the exact
//     rounded quotient shifted strictly below num / den via 128-bit integer
//     division.
// * 8 <= exp_diff < ATAN2_ASYMP_EXP_DIFF (2^-56 < num / den < 2^-7):
//     Evaluate u = final_sign * num / den in DoubleDouble with idx = 0,
//     approximate atan(u) ~ u + u^3 * P(u^2), apply Ziv's test (relative
//     bound 2^-63 when const_term == 0, absolute 2^-69 otherwise), and fall
//     back to atan2_accurate (Frac128 -> Frac256).
// * exp_diff < 8 (main range, hot path for min_exp in
//   [ATAN2_HOT_MIN_EXP, ATAN2_HOT_MAX_EXP)):
//     Perform range reduction mod 2^-6 = 1/64 around k = 2^-6 * idx with
//     idx in [0, 64] approximating round(64 * num / den):
//       atan(num / den) = atan(k) + atan(u)
//       u = (64 * num - idx * den) / (64 * den + idx * num)
//       |u| < 2^-7 + 2^-9
//     Evaluate u in DoubleDouble, approximate atan(u) ~ u + u^3 * P(u^2) with
//     ATAN2_COEFFS, test Ziv's bound ERR = 2^-69, and fall back to
//     atan2_accurate (Frac128 -> Frac256).
LIBC_ALWAYS_INLINE double atan2(double y, double x) {
  using namespace atan_double_internal;

  FPBits x_bits(x), y_bits(y);
  uint64_t x_u = x_bits.uintval();
  uint64_t y_u = y_bits.uintval();
  uint64_t x_abs = x_u & ~FPBits::SIGN_MASK;
  uint64_t y_abs = y_u & ~FPBits::SIGN_MASK;

  bool recip = x_abs < y_abs;
  uint64_t max_abs = recip ? y_abs : x_abs;
  uint64_t min_abs = recip ? x_abs : y_abs;

  uint32_t max_exp = static_cast<uint32_t>(max_abs >> FPBits::FRACTION_LEN);
  uint32_t min_exp = static_cast<uint32_t>(min_abs >> FPBits::FRACTION_LEN);
  uint32_t exp_diff = max_exp - min_exp;

  // Handle NaN, +-Inf, +-0, subnormals, extreme exponents, and exp_diff >= 8.
  if (LIBC_UNLIKELY(exp_diff >= 8u ||
                    (min_exp - ATAN2_HOT_MIN_EXP) >=
                        (ATAN2_HOT_MAX_EXP - ATAN2_HOT_MIN_EXP)))
    return atan2_exceptional(y, x);

  double max_d = FPBits(max_abs).get_val();
  double min_d = FPBits(min_abs).get_val();

  // Pre-scale max_d and min_d by 2^6 = 64 in parallel with index computation.
  constexpr double SCALE = 64.0;
  double den_scaled = max_d * SCALE;
  double num_scaled = min_d * SCALE;

  unsigned idx = atan2_index_n6(max_abs, min_abs, exp_diff);
  uint64_t octant = ((x_u >> 61) & 4ULL) | ((y_u >> 62) & 2ULL) |
                    static_cast<uint64_t>(recip);

  double final_sign;
  DoubleDouble const_term = atan2_octant_const(octant, idx, final_sign);

  // DoubleDouble range reduction:
  //   u = u.hi + u.lo
  //     ~ final_sign * (64 * min_d - k * max_d) / (64 * max_d + k * min_d)
  double k = idx_to_double(idx);
  DoubleDouble u = atan2_range_reduction</*N_BITS=*/6>(
      max_d, min_d, den_scaled, num_scaled, final_sign, k);

  // Evaluate atan2(y, x) ~ const_term + u.hi + u.lo + u.hi^3 * P(u.hi^2):
  double u_sq = u.hi * u.hi;
  double u_3 = u.hi * u_sq;
  // r.hi + r.lo = const_term.hi + u.hi
  // Error <= 2^-103 since |r.hi| < 4 and const_term.hi is a multiple of 2^-51.
  DoubleDouble r = fputil::exact_add</*FAST2SUM=*/true>(const_term.hi, u.hi);
  // p ~ -1/3 + u.hi^2/5 - u.hi^4/7 + u.hi^6/9
  double p = fputil::estrin_polyeval(u_sq, ATAN2_COEFFS);
  // poly ~ u.lo - u.hi^3/3 + u.hi^5/5 - u.hi^7/7 + u.hi^9/9
  double poly = fputil::multiply_add(u_3, p, u.lo);

  // Ziv rounding test with ERR = 2^-69.
  // Error bounds for all rounding modes (FMA and non-FMA):
  //   table + octant const: < 2^-102
  //   division + den_r:     < 2^-83   (< 2^-105 on FMA)
  //   dropped cross term:   < 2^-70   (|u.lo| * (|u.hi| + |u.lo|)^2)
  //   polynomial approx:    < 2^-75
  //   polynomial rounding:  < 2^-71
  //   FastTwoSum:           <= 2^-103
  //   Ziv summation:        <= 2^-74
  // Total error < 2^-69.
  // Apply +-ERR to lo_base so it runs in parallel with poly.
  constexpr double ERR = 0x1.0p-69;
  double lo_base = const_term.lo + r.lo;
  double lo_l = lo_base - ERR;
  double lo_u = lo_base + ERR;
  double lower = r.hi + (lo_l + poly);
  double upper = r.hi + (lo_u + poly);
  if (LIBC_UNLIKELY(lower != upper))
    return atan2_accurate_normal(y, x);
  return upper;
}

} // namespace double_eval
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_ATAN2_DOUBLE_EVAL_H
