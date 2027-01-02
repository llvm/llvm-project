//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Fast and small-table double-precision implementations of atan2(y, x) with
/// < 1 ULP accuracy in FE_TONEAREST and < 2 ULP for all rounding modes.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_ATAN2_DOUBLE_EVAL_FAST_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_ATAN2_DOUBLE_EVAL_FAST_H

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "src/__support/CPP/bit.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/double_double.h"
#include "src/__support/FPUtil/multiply_add.h"
#include "src/__support/FPUtil/polyeval.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/macros/properties/cpu_features.h"
#include "src/__support/math/atan2_utils.h"
#include "src/__support/sign.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {

namespace atan_double_internal {
namespace fast {

// Biased exponent range [ATAN2_FAST_MIN_EXP, ATAN2_FAST_MAX_EXP) for
// min(|x|, |y|) on the double_eval_fast hot path (where exp_diff < 5):
// - Lower bound 64 (2^-959): for idx in [2, 64] (k = idx * 2^-6), every
//   nonzero residual num_r = final_sign * (min_d - k * max_d) has
//   |num_r| >= 2^(min_exp - 1023 - 58) >= 2^-1017, and non-FMA
//   p_lo = ks * a_s.lo has |p_lo| >= 2^(min_exp - 1023 - 57) >= 2^-1016,
//   keeping all intermediates strictly normal (no subnormal flush under
//   FTZ/DAZ and no spurious FE_UNDERFLOW).
// - Upper bound 0x7f9 (2^1018): with exp_diff < 5, max_exp <= 0x7fd (< 2^1023),
//   keeping den_r = max_d + k * min_d <= 2 * max_d < DBL_MAX with no overflow.
LIBC_INLINE_VAR constexpr uint32_t ATAN2_FAST_MIN_EXP = 64u;
LIBC_INLINE_VAR constexpr uint32_t ATAN2_FAST_MAX_EXP = 0x7f9u;

// Biased exponent range for min(|x|, |y|) on the double_eval_small hot path
// (where exp_diff < 5 and atan2_range_reduction<3> uses non-FMA div<false>):
// - Lower bound 200 (2^-823): keeps non-FMA p_ll normal with no underflow.
// - Upper bound 0x7e8 (2^1001): keeps 8 * max_d + idx * min_d < 2^1011 normal.
LIBC_INLINE_VAR constexpr uint32_t ATAN2_SMALL_MIN_EXP = 200u;
LIBC_INLINE_VAR constexpr uint32_t ATAN2_SMALL_MAX_EXP = 0x7e8u;

// Exponent difference cutoffs for fast/small atan2:
// - exp_diff >= 28 (|y / x| < 2^-27) in Quadrant I/IV:
//     |atan(r) - r| < r^3 / 3 < ulp(r) / 6, so returning y / x stays within
//     < 1 ULP in FE_TONEAREST and < 2 ULP for all rounding modes.
// - exp_diff >= 56 (min / max < 2^-55) with nonzero base constant:
//     0 < (base +- atan(r)) - base.hi < 3 * 2^-55 + 2^-55 = 2^-53
//                                     <= ulp(base.hi) / 2,
//   so returning +-base.hi stays within < 1 ULP for all rounding modes.
LIBC_INLINE_VAR constexpr uint32_t ATAN2_FAST_LINEAR_EXP_DIFF = 28u;
LIBC_INLINE_VAR constexpr uint32_t ATAN2_FAST_ASYMP_EXP_DIFF = 56u;

// Core 64-interval single-division evaluation for exp_diff < 5.
// Because exp_diff < 5 guarantees idx >= 2 and ulp(u) <= ulp(atan2) / 4:
//   num_r error:  0 ULP (exact for all rounding modes, FMA and non-FMA)
//   den_r error:  <= 1/8 ULP RN (<= 1/4 ULP directed)
//   div error:    <= 1/8 ULP RN (<= 1/4 ULP directed)
//   delta error:  <= 1/8 ULP RN (<= 1/4 ULP directed)
//   final add:    <= 1/2 ULP RN (<= 1 ULP directed)
// Total error <= 7/8 ULP in FE_TONEAREST and <= 7/4 ULP in directed modes.
LIBC_ALWAYS_INLINE double atan2_fast_core(double max_d, double min_d,
                                          uint64_t max_abs, uint64_t min_abs,
                                          uint32_t exp_diff, uint64_t octant) {
  unsigned idx = atan2_index_n6(max_abs, min_abs, exp_diff);
  double k = idx_to_scaled_n6(idx);

  double final_sign;
  DoubleDouble base = atan2_octant_const(octant, idx, final_sign);

  // num_r = final_sign * (min_d - k * max_d) (exact for all rounding modes).
  double ks = k * final_sign;
  double bs = min_d * final_sign;

#ifdef LIBC_TARGET_CPU_HAS_FMA_DOUBLE
  double num_r = fputil::multiply_add(-ks, max_d, bs);
#else
  // k = idx * 2^-6 has at most 6 significant bits (or 1 bit for idx == 64),
  // so splitting off the low 6 mantissa bits of max_d makes ks * a_s.hi and
  // ks * a_s.lo exact for all rounding modes.
  DoubleDouble a_s = fputil::bit_split</*N=*/6>(max_d);
  double p_hi = ks * a_s.hi;
  double p_lo = ks * a_s.lo;
  double num_r = (bs - p_hi) - p_lo;
#endif // LIBC_TARGET_CPU_HAS_FMA_DOUBLE

  // den_r = max_d + k * min_d
  double den_r = fputil::multiply_add(k, min_d, max_d);
  // u ~ final_sign * (min_d - k * max_d) / (max_d + k * min_d)
  double u = num_r / den_r;

  // Evaluate atan2(y, x) ~ base.hi + (u + (base.lo + u^3 * P(u^2))):
  double u_sq = u * u;
  double u_3 = u * u_sq;
  // p ~ -1/3 + u^2/5 - u^4/7 + u^6/9
  double p = fputil::estrin_polyeval(u_sq, ATAN2_COEFFS);
  // poly_term ~ base.lo - u^3/3 + u^5/5 - u^7/7 + u^9/9
  double poly_term = fputil::multiply_add(u_3, p, base.lo);
  // delta ~ base.lo + atan(u)
  double delta = u + poly_term;
  return base.hi + delta;
}

// Core 8-interval DoubleDouble evaluation for exp_diff < 5 using ATAN_I_SMALL.
// Total error < 1 ULP in FE_TONEAREST and < 2 ULP in directed modes.
LIBC_ALWAYS_INLINE double atan2_small_core(double max_d, double min_d,
                                           uint64_t max_abs, uint64_t min_abs,
                                           uint32_t exp_diff, uint64_t octant) {
  unsigned idx = atan2_index_small(max_abs, min_abs, exp_diff);
  constexpr double SCALE = 8.0;
  double final_sign;
  DoubleDouble base = atan2_octant_const_small(octant, idx, final_sign);

  // DoubleDouble range reduction:
  //   u = u.hi + u.lo
  //     ~ final_sign * (8 * min_d - idx * max_d) / (8 * max_d + idx * min_d)
  double k = idx_to_double(idx);
  DoubleDouble u = atan2_range_reduction</*N_BITS=*/3>(
      max_d, min_d, max_d * SCALE, min_d * SCALE, final_sign, k);

  double u_sq = u.hi * u.hi;
  double u_3 = u.hi * u_sq;
  // r.hi + r.lo = base.hi + u.hi
  DoubleDouble r = fputil::exact_add</*FAST2SUM=*/true>(base.hi, u.hi);
  // p ~ -1/3 + u.hi^2/5 - u.hi^4/7 + u.hi^6/9 - u.hi^8/11
  double p = fputil::estrin_polyeval(u_sq, ATAN2_SMALL_COEFFS);
  double lo_sum = base.lo + u.lo;
  // poly_term ~ base.lo + u.lo - u.hi^3/3 + ... - u.hi^11/11
  double poly_term = fputil::multiply_add(u_3, p, lo_sum);
  double r_lo = r.lo + poly_term;
  return r.hi + r_lo;
}

// Handle inputs outside the hot path for double_eval_fast (SMALL == false)
// and double_eval_small (SMALL == true). Parameterizing on SMALL ensures
// double_eval_small never references ATAN_I or INV_MANT.
template <bool SMALL>
LIBC_COLD LIBC_NOINLINE LIBC_INLINE double atan2_fast_exceptional(double y,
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
    return y_neg ? -PI.hi : PI.hi;
  }
  if (x == 0.0)
    return y_neg ? -PI_OVER_2.hi : PI_OVER_2.hi;
  if (x_bits.is_inf()) {
    if (y_bits.is_inf()) {
      double mag = x_neg ? THREE_PI_OVER_4.hi : PI_OVER_4.hi;
      return y_neg ? -mag : mag;
    }
    if (!x_neg)
      return FPBits::zero(y_sign).get_val();
    return y_neg ? -PI.hi : PI.hi;
  }
  if (y_bits.is_inf())
    return y_neg ? -PI_OVER_2.hi : PI_OVER_2.hi;

  // Finite normal Quadrant I/IV linear range: for 28 <= x_exp - y_exp <= 1021,
  // |y / x| > 2^-1022 is strictly normal for all rounding modes, avoiding
  // normalization and scaling.
  uint32_t x_exp = static_cast<uint32_t>(x_abs >> FPBits::FRACTION_LEN);
  uint32_t y_exp = static_cast<uint32_t>(y_abs >> FPBits::FRACTION_LEN);
  if (!x_neg && y_exp != 0u && x_exp - y_exp >= ATAN2_FAST_LINEAR_EXP_DIFF &&
      x_exp - y_exp <= 1021u)
    return y / x;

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
  uint32_t exp_diff = static_cast<uint32_t>(max_e - min_e);

  // Quadrant I/IV linear range: exp_diff >= 28 (|y / x| < 2^-27).
  // |atan(r) - r| < r^3 / 3 < ulp(r) / 6.
  if (!x_neg && !recip && exp_diff >= ATAN2_FAST_LINEAR_EXP_DIFF) {
    int e_diff = ey - ex;
    if (e_diff >= -1021) {
      double y_norm = FPBits::create_value(y_sign, FPBits::EXP_BIAS,
                                           my & FPBits::FRACTION_MASK)
                          .get_val();
      double x_norm = FPBits::create_value(Sign::POS, FPBits::EXP_BIAS,
                                           mx & FPBits::FRACTION_MASK)
                          .get_val();
      double scale =
          FPBits::create_value(
              Sign::POS, static_cast<uint64_t>(FPBits::EXP_BIAS + e_diff), 0)
              .get_val();
      return (y_norm / x_norm) * scale;
    }
    // Result is < 2^-1020 (subnormal or underflow): x is guaranteed normal,
    // so hardware y / x handles subnormal rounding, FE_UNDERFLOW, and FTZ.
    double res = y / x;
    if (FPBits(res).abs().uintval() < FPBits::min_normal().uintval())
      fputil::set_errno_if_required(ERANGE);
    return res;
  }

  // Nonzero base constant asymptotic range: exp_diff >= 56 (min / max < 2^-55).
  if (exp_diff >= ATAN2_FAST_ASYMP_EXP_DIFF) {
    double base_mag = recip ? PI_OVER_2.hi : PI.hi;
    return y_neg ? -base_mag : base_mag;
  }

  // Normalized operands: max_d in [1, 2), min_d in [2^-exp_diff,
  // 2^(-exp_diff + 1)) with exp_diff < 56.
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

  // Small ratios: 5 <= exp_diff < 56 (|u| < 2^-4).
  // Use DoubleDouble division so Quadrant I/IV avoids binade-crossing ULP
  // amplification, keeping error < 1 ULP in RN and < 2 ULP in directed modes.
  if (exp_diff >= 5u) {
    double final_sign = CONST_ADJ[octant].final_sign;
    DoubleDouble const_term = CONST_ADJ[octant].adj;
    DoubleDouble u = fputil::div</*ACCURATE=*/false>(min_d * final_sign,
                                                     DoubleDouble{0.0, max_d});
    double u_sq = u.hi * u.hi;
    double u_3 = u.hi * u_sq;
    // p ~ -1/3 + u.hi^2/5 - u.hi^4/7 + u.hi^6/9 - u.hi^8/11
    double p = fputil::estrin_polyeval(u_sq, ATAN2_SMALL_COEFFS);
    double poly = fputil::multiply_add(u_3, p, u.lo);
    if (!x_neg && !recip)
      return u.hi + poly;
    DoubleDouble r = fputil::exact_add</*FAST2SUM=*/true>(const_term.hi, u.hi);
    double r_lo = r.lo + (const_term.lo + poly);
    return r.hi + r_lo;
  }

  // Normalized main range (exp_diff < 5) for subnormals or extreme exponents.
  if constexpr (SMALL)
    return atan2_small_core(max_d, min_d, max_norm_u, min_norm_u, exp_diff,
                            octant);
  else
    return atan2_fast_core(max_d, min_d, max_norm_u, min_norm_u, exp_diff,
                           octant);
}

} // namespace fast
} // namespace atan_double_internal

namespace double_eval_fast {

// Fast double-precision atan2(y, x) with error < 1 ULP in FE_TONEAREST and
// < 2 ULP for all rounding modes.
//
// Let:
//   num = min(|x|, |y|)
//   den = max(|x|, |y|)
//   exp_diff = exp(den) - exp(num)
// We divide finite nonzero inputs into the following cases:
// * exp_diff < 5 (hot path for min_exp in
//   [ATAN2_FAST_MIN_EXP, ATAN2_FAST_MAX_EXP)):
//     Perform range reduction mod 2^-6 = 1/64 around k = 2^-6 * idx. Since
//     exp_diff < 5 implies num / den > 2^-5, idx >= 2 and
//       |u| < 2^-7 + 2^-9,  ulp(u) <= ulp(atan(num / den)) / 4.
//     Single-double division u = final_sign * (num - k * den) / (den + k * num)
//     and ATAN2_COEFFS achieve <= 7/8 ULP in RN and <= 7/4 ULP in directed
//     rounding modes.
// * 5 <= exp_diff < 56 (and exp_diff < 28 in Quadrant I/IV):
//     Evaluate u = final_sign * num / den in DoubleDouble with idx = 0
//     (|u| < 2^-4) and approximate atan(u) with ATAN2_SMALL_COEFFS.
// * exp_diff >= 28 in Quadrant I/IV (|y / x| < 2^-27):
//     Return y / x (error < 1 ULP in RN, < 2 ULP in directed modes).
// * exp_diff >= 56 with nonzero base constant (num / den < 2^-55):
//     Return sign(y) * {PI.hi, PI_OVER_2.hi} (error < 1 ULP).
LIBC_ALWAYS_INLINE double atan2(double y, double x) {
  using namespace atan_double_internal;
  using namespace atan_double_internal::fast;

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

  if (LIBC_UNLIKELY(exp_diff >= 5u ||
                    (min_exp - ATAN2_FAST_MIN_EXP) >=
                        (ATAN2_FAST_MAX_EXP - ATAN2_FAST_MIN_EXP)))
    return atan2_fast_exceptional</*SMALL=*/false>(y, x);

  double max_d = FPBits(max_abs).get_val();
  double min_d = FPBits(min_abs).get_val();
  uint64_t octant = ((x_u >> 61) & 4ULL) | ((y_u >> 62) & 2ULL) |
                    static_cast<uint64_t>(recip);
  return atan2_fast_core(max_d, min_d, max_abs, min_abs, exp_diff, octant);
}

} // namespace double_eval_fast

namespace double_eval_small {

// Small-table double-precision atan2(y, x) using 8 intervals (ATAN_I_SMALL)
// with error < 1 ULP in FE_TONEAREST and < 2 ULP for all rounding modes.
//
// Uses the same exceptional and small-ratio paths as double_eval_fast, and on
// the hot path (exp_diff < 5, min_exp in
// [ATAN2_SMALL_MIN_EXP, ATAN2_SMALL_MAX_EXP)) performs 8-interval DoubleDouble
// range reduction with atan2_index_small (|u| < 2^-4 + 2^-11) and
// ATAN2_SMALL_COEFFS (< 1 ULP in RN, < 2 ULP in directed modes), with no
// reference to ATAN_I or INV_MANT.
LIBC_ALWAYS_INLINE double atan2(double y, double x) {
  using namespace atan_double_internal;
  using namespace atan_double_internal::fast;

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

  if (LIBC_UNLIKELY(exp_diff >= 5u ||
                    (min_exp - ATAN2_SMALL_MIN_EXP) >=
                        (ATAN2_SMALL_MAX_EXP - ATAN2_SMALL_MIN_EXP)))
    return atan2_fast_exceptional</*SMALL=*/true>(y, x);

  double max_d = FPBits(max_abs).get_val();
  double min_d = FPBits(min_abs).get_val();
  uint64_t octant = ((x_u >> 61) & 4ULL) | ((y_u >> 62) & 2ULL) |
                    static_cast<uint64_t>(recip);
  return atan2_small_core(max_d, min_d, max_abs, min_abs, exp_diff, octant);
}

} // namespace double_eval_small

} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_ATAN2_DOUBLE_EVAL_FAST_H
