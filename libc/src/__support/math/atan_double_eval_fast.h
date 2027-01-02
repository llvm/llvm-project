//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Fast and small-table double-precision implementations of atan(x) with
/// ~1 ULP accuracy.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_ATAN_DOUBLE_EVAL_FAST_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_ATAN_DOUBLE_EVAL_FAST_H

#include "hdr/fenv_macros.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/double_double.h"
#include "src/__support/FPUtil/fp_bitwise.h"
#include "src/__support/FPUtil/multiply_add.h"
#include "src/__support/FPUtil/polyeval.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/macros/properties/cpu_features.h"
#include "src/__support/math/atan2_utils.h"
#include "src/__support/math/atan_utils.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {

namespace atan_double_internal {
namespace fast {

// Lower bound for fast/small atan main range: 2^-27.
// For |x| < 2^-27:
//   |atan(x) - x| < |x|^3 / 3 < |x| * 2^-54 / 3 < ulp(x) / 6.
// Returning x stays within 1 ULP and avoids subnormal underflow in x^3.
LIBC_INLINE_VAR constexpr uint64_t ATAN_FAST_MIN = 0x3e40'0000'0000'0000ULL;

// Upper bound for fast/small atan main range: 2^54.
// For |x| >= 2^54, atan(1 / |x|) <= 2^-54 < pi/2 - PI_OVER_2.hi, so:
//   0 < |atan(x)| - PI_OVER_2.hi < pi/2 - PI_OVER_2.hi < ulp(pi/2) / 2.
// Returning sign(x) * PI_OVER_2.hi stays within 1 ULP and avoids overflow.
LIBC_INLINE_VAR constexpr uint64_t ATAN_FAST_MAX = 0x4350'0000'0000'0000ULL;

LIBC_INLINE_VAR constexpr double PI_HI_TBL[2] = {0.0, PI_OVER_2.hi};
LIBC_INLINE_VAR constexpr double PI_LO_TBL[2] = {0.0, PI_OVER_2.lo};
LIBC_INLINE_VAR constexpr double S_BASE_TBL[2] = {1.0, -1.0};
LIBC_INLINE_VAR constexpr double S_NUM_TBL[2] = {-1.0, 1.0};

// Handle inputs outside [ATAN_FAST_MIN, ATAN_FAST_MAX) (including +-0,
// subnormals, +-Inf, and NaN) for fast/small atan.
LIBC_COLD LIBC_NOINLINE LIBC_INLINE double atan_fast_exceptional(double x) {
  using FPBits = fputil::FPBits<double>;
  FPBits x_bits(x);
  uint64_t x_abs = x_bits.abs().uintval();

  // |x| < ATAN_FAST_MIN (including +-0 and subnormals):
  if (x_abs < ATAN_FAST_MIN)
    return x;

  // NaN:
  if (x_abs > 0x7ff0'0000'0000'0000ULL) {
    if (x_bits.is_signaling_nan()) {
      fputil::raise_except_if_required(FE_INVALID);
      return FPBits::quiet_nan().get_val();
    }
    return x + x;
  }

  // |x| >= ATAN_FAST_MAX (including +-Inf):
  return x_bits.is_neg() ? -PI_OVER_2.hi : PI_OVER_2.hi;
}

} // namespace fast
} // namespace atan_double_internal

namespace double_eval_fast {

// Fast double-precision atan(x) with error < 1 ULP in FE_TONEAREST and
// < 2 ULP for all rounding modes.
//
// To compute atan(x), we divide it into the following cases:
// * |x| < ATAN_FAST_MIN:
//     Return x (error < ulp(x) / 6).
// * ATAN_FAST_MIN <= |x| <= 1:
//     Perform range reduction mod 2^-6 = 1/64, remapping idx == 1 to 0.
//     Let k = 2^-6 * idx with idx in {0, 2, 3, ..., 64}:
//       atan(x) = sign(x) * (atan(k) + atan(u))
//       u = (|x| - k) / (1 + k * |x|)
// * 1 < |x| < ATAN_FAST_MAX:
//     Apply atan(x) = sign(x) * (pi/2 - atan(y)) with y = 1 / |x|, then reduce
//     y mod 2^-6 = 1/64 with idx == 1 remapped to 0:
//       atan(x) = sign(x) * (pi/2 - atan(k) - atan(u))
//       u = (1 - k * |x|) / (|x| + k)
// * |x| >= ATAN_FAST_MAX:
//     Return sign(x) * PI_OVER_2.hi (error < ulp(pi/2) / 2).
//
// Remapping idx == 1 to 0 keeps idx == 0 exact with:
//   |u| <= 2/85 < 2^-6 + 2^-7 + 2^-12
// and ensures ulp(u) <= ulp(atan(min(|x|, 1) / max(|x|, 1))) / 2 for idx >= 2.
// Approximate atan(u) with ATAN2_FAST_COEFFS:
//   atan(u) ~ u + u^3 * P(u^2)
//   |atan(u) - (u + u^3 * P(u^2))| < 2^-69  (relative < 2^-64)
LIBC_ALWAYS_INLINE double atan(double x) {
  using namespace atan_double_internal;
  using namespace atan_double_internal::fast;

  uint64_t x_u = FPBits(x).uintval();
  uint64_t sign_u = x_u & FPBits::SIGN_MASK;
  uint64_t x_abs = x_u & ~FPBits::SIGN_MASK;

  // Handle inputs outside [ATAN_FAST_MIN, ATAN_FAST_MAX) (including +-0,
  // subnormals, +-Inf, and NaN).
  if (LIBC_UNLIKELY((x_abs - ATAN_FAST_MIN) >= (ATAN_FAST_MAX - ATAN_FAST_MIN)))
    return atan_fast_exceptional(x);

  double ax = FPBits(x_abs).get_val();
  double sign_d = FPBits(sign_u).get_val();
  unsigned gt1 = static_cast<unsigned>(x_abs > 0x3ff0'0000'0000'0000ULL);

  unsigned idx = atan_index_n6</*SKIP1=*/true>(x_abs, gt1 != 0);
  double k = idx_to_scaled_n6(idx);
  double a = (ax > 1.0) ? ax : 1.0;
  double b = (ax < 1.0) ? ax : 1.0;

  // Propagate sign(x) and gt1 sign into ks, bs before division so u and the
  // polynomial accumulate with the true sign of x for all rounding modes:
  //   num_r = ks * a - bs = (sign(x) * s_base) * (b - k * a) (exact).
  double s_num = fputil::fp_xor(S_NUM_TBL[gt1], sign_d);
  double ks = k * s_num;
  double bs = b * s_num;

#ifdef LIBC_TARGET_CPU_HAS_FMA_DOUBLE
  double num_r = fputil::multiply_sub(ks, a, bs);
#else
  // k = idx * 2^-6 has at most 6 significant bits for idx < 64 (and idx == 64
  // gives k == 1.0), so splitting off the low 6 mantissa bits of a makes
  // ks * a_s.hi and ks * a_s.lo exact for all rounding modes.
  DoubleDouble a_s = fputil::bit_split</*N=*/6>(a);
  double p_hi = ks * a_s.hi;
  double p_lo = ks * a_s.lo;
  double num_r = (p_hi - bs) + p_lo;
#endif // LIBC_TARGET_CPU_HAS_FMA_DOUBLE

  // den_r = a + k * b
  double den_r = fputil::multiply_add(k, b, a);
  // u ~ (sign(x) * s_base) * (b - k * a) / (a + k * b)
  double u = num_r / den_r;

  // base_hi + base_lo = sign(x) * (gt1 * pi/2 + s_base * ATAN_I[idx]).
  // Since ATAN_I[idx].hi is a multiple of 2^-51, base_hi is exact for all
  // rounding modes.
  double s_base = S_BASE_TBL[gt1];
  double base_hi_mag = fputil::multiply_add(
      s_base, atan_internal::ATAN_I[idx].hi, PI_HI_TBL[gt1]);
  double base_lo_mag = fputil::multiply_add(
      s_base, atan_internal::ATAN_I[idx].lo, PI_LO_TBL[gt1]);
  double base_hi = fputil::fp_xor(base_hi_mag, sign_d);
  double base_lo = fputil::fp_xor(base_lo_mag, sign_d);

  // Evaluate atan(x) ~ base_hi + (u + (base_lo + u^3 * P(u^2))):
  double u_sq = u * u;
  double u_3 = u * u_sq;
  // p ~ -1/3 + u^2/5 - u^4/7 + u^6/9
  double p = fputil::estrin_polyeval(u_sq, ATAN2_FAST_COEFFS);
  // poly_term ~ base_lo - u^3/3 + u^5/5 - u^7/7 + u^9/9
  double poly_term = fputil::multiply_add(u_3, p, base_lo);
  // delta ~ base_lo + atan(u)
  double delta = u + poly_term;
  return base_hi + delta;
}

} // namespace double_eval_fast

namespace double_eval_small {

// Small-table double-precision atan(x) using 8 intervals (ATAN_I_SMALL)
// with error < 1 ULP in FE_TONEAREST and < 2 ULP for all rounding modes.
//
// To compute atan(x), we divide it into the following cases:
// * |x| < ATAN_FAST_MIN:
//     Return x (error < ulp(x) / 6).
// * ATAN_FAST_MIN <= |x| <= 1:
//     Perform range reduction mod 2^-3 = 1/8.
//     Let k = 2^-3 * idx with idx in [0, 8] approximating round(8 * |x|):
//       atan(x) = sign(x) * (atan(k) + atan(u))
//       u = (8 * |x| - idx) / (8 + idx * |x|)
// * 1 < |x| < ATAN_FAST_MAX:
//     Apply atan(x) = sign(x) * (pi/2 - atan(1 / |x|)) and reduce 1 / |x|
//     mod 2^-3 = 1/8:
//       atan(x) = sign(x) * (pi/2 - atan(k) - atan(u))
//       u = (8 - idx * |x|) / (8 * |x| + idx)
// * |x| >= ATAN_FAST_MAX:
//     Return sign(x) * PI_OVER_2.hi (error < ulp(pi/2) / 2).
//
// In the two main ranges, |u| < 2^-4 + 2^-11. We compute u in double-double
// and approximate atan(u) ~ u + u^3 * P(u^2) with ATAN2_SMALL_COEFFS:
//   division error:     < 2^-77 * |u.hi|  (< 2^-99 * |u.hi| on FMA)
//   dropped cross term: <= 2^-51 * |u.hi|^3 < 2^-62
//   polynomial approx:  < 2^-64  (relative < 2^-60)
LIBC_ALWAYS_INLINE double atan(double x) {
  using namespace atan_double_internal;
  using namespace atan_double_internal::fast;

  uint64_t x_u = FPBits(x).uintval();
  uint64_t sign_u = x_u & FPBits::SIGN_MASK;
  uint64_t x_abs = x_u & ~FPBits::SIGN_MASK;

  // Handle inputs outside [ATAN_FAST_MIN, ATAN_FAST_MAX) (including +-0,
  // subnormals, +-Inf, and NaN).
  if (LIBC_UNLIKELY((x_abs - ATAN_FAST_MIN) >= (ATAN_FAST_MAX - ATAN_FAST_MIN)))
    return atan_fast_exceptional(x);

  double ax = FPBits(x_abs).get_val();
  double sign_d = FPBits(sign_u).get_val();
  constexpr uint64_t ONE_BITS = 0x3ff0'0000'0000'0000ULL;
  bool recip = x_abs > ONE_BITS;
  uint32_t exp_x = static_cast<uint32_t>(x_abs >> FPBits::FRACTION_LEN);
  uint32_t exp_diff = recip ? (exp_x - 0x3ffu) : (0x3ffu - exp_x);
  uint64_t max_abs = recip ? x_abs : ONE_BITS;
  uint64_t min_abs = recip ? ONE_BITS : x_abs;

  // For exp_diff >= 5, num / den < 2^-4 = 1/16 (half of the 1/8 table step),
  // so round(8 * num / den) = 0.
  unsigned idx =
      (exp_diff < 5u) ? atan2_index_small(max_abs, min_abs, exp_diff) : 0u;

  constexpr double SCALE = 8.0;
  double x_scaled = ax * SCALE;
  double den = recip ? ax : 1.0;
  double num = recip ? 1.0 : ax;
  double den_scaled = recip ? x_scaled : SCALE;
  double num_scaled = recip ? SCALE : x_scaled;

  // DoubleDouble range reduction:
  //   u = u.hi + u.lo
  //     ~ final_sign * (8 * num - k * den) / (8 * den + k * num)
  double final_sign = fputil::fp_xor(recip ? -1.0 : 1.0, sign_d);
  double k = idx_to_double(idx);
  DoubleDouble u = atan2_range_reduction</*N_BITS=*/3>(
      den, num, den_scaled, num_scaled, final_sign, k);

  // base_hi + base_lo = sign(x) * (recip ? (pi/2 - atan(k/8)) : atan(k/8)).
  // Since ATAN_I_SMALL[idx].hi is a multiple of 2^-51, base_hi is exact for
  // all rounding modes.
  double base_hi_mag =
      recip ? (PI_OVER_2.hi - ATAN_I_SMALL[idx].hi) : ATAN_I_SMALL[idx].hi;
  double base_lo_mag =
      recip ? (PI_OVER_2.lo - ATAN_I_SMALL[idx].lo) : ATAN_I_SMALL[idx].lo;
  double base_hi = fputil::fp_xor(base_hi_mag, sign_d);
  double base_lo = fputil::fp_xor(base_lo_mag, sign_d);

  // Evaluate atan(x) ~ base_hi + u.hi + base_lo + u.lo + u.hi^3 * P(u.hi^2):
  double u_sq = u.hi * u.hi;
  double u_3 = u.hi * u_sq;
  // r.hi + r.lo = base_hi + u.hi
  // Error <= 2^-105 since base_hi == 0 or lsb(base_hi) >= 2^-51.
  DoubleDouble r = fputil::exact_add</*FAST2SUM=*/true>(base_hi, u.hi);
  // p ~ -1/3 + u.hi^2/5 - u.hi^4/7 + u.hi^6/9 - u.hi^8/11
  double p = fputil::estrin_polyeval(u_sq, ATAN2_SMALL_COEFFS);
  double lo_sum = base_lo + u.lo;
  // poly_term ~ base_lo + u.lo - u.hi^3/3 + u.hi^5/5 - u.hi^7/7 + u.hi^9/9 -
  //             u.hi^11/11
  double poly_term = fputil::multiply_add(u_3, p, lo_sum);
  // r_lo ~ r.lo + base_lo + u.lo + u.hi^3 * P(u.hi^2)
  double r_lo = r.lo + poly_term;
  return r.hi + r_lo;
}

} // namespace double_eval_small

} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_ATAN_DOUBLE_EVAL_FAST_H
