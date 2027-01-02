//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Hardware single-precision implementation of hypotf.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF_FLOAT_EVAL_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF_FLOAT_EVAL_H

#include "hdr/fenv_macros.h"
#include "src/__support/CPP/bit.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/double_double.h"
#include "src/__support/FPUtil/except_value_utils.h"
#include "src/__support/FPUtil/multiply_add.h"
#include "src/__support/FPUtil/sqrt.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/macros/properties/cpu_features.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace float_eval {

namespace hypotf_float_internal {

struct ISqrtResult50 {
  uint32_t root;
  uint32_t rem;
};

// Exact integer square root for sum in [2^(2*root_msb), 2^(2*root_msb + 2)),
// 1 <= root_msb <= 24, initialized from a single hardware float sqrt without
// double operations, divisions, or float-to-integer conversions.
// Returns root = floor(sqrt(sum)) and rem = sum - root^2.
//
// Error analysis for all four IEEE 754 rounding modes:
//   Let:
//     s = sum * 2^(-2 * root_msb) in [1, 4)
//     s_f = trunc24(s) in [1, 4 - 2^-22]
//     r_f = sqrt(s_f) in [1.0f, 2.0f]
//   Then:
//     |r_f - sqrt(s)| < (1 + 1 / sqrt(2)) * 2^-23 < (7 / 4) * 2^-23.
//   Bit-extracting y_hat = r_f * 2^23 in [2^23, 2^24] is exact:
//   - For root_msb = 24: y = y_hat << 1 satisfies
//       |y - sqrt(sum)| < 7 / 2
//       |y - floor(sqrt(sum))| <= 4
//       |sum - y^2| < 2^28 < 2^31.
//   - For 1 <= root_msb <= 23: y = y_hat >> (23 - root_msb) satisfies
//       |y - sqrt(sum)| < 11 / 4
//       |y - floor(sqrt(sum))| <= 3
//       |sum - y^2| < 2^27 < 2^31.
//   Hence int32_t(uint32_t(sum) - y * y) recovers the exact signed residual.
LIBC_INLINE ISqrtResult50 isqrt_u50(uint64_t sum, int root_msb) {
  // Normalize top 32 bits of sum into [2^30, 2^32), representing s * 2^30.
  uint32_t x32 = (root_msb >= 15)
                     ? static_cast<uint32_t>(
                           sum >> static_cast<unsigned>(2 * root_msb - 30))
                     : (static_cast<uint32_t>(sum)
                        << static_cast<unsigned>(30 - 2 * root_msb));

  // Extract top 24 bits of x32 into normal float s_f in [1, 4 - 2^-22].
  bool ge2 = (x32 >> 31) != 0;
  uint32_t s_exp = (127U + (ge2 ? 1U : 0U)) << 23;
  uint32_t s_mant = (x32 >> (ge2 ? 8U : 7U)) & 0x7F'FFFFU;
  float s_f = cpp::bit_cast<float>(s_exp | s_mant);
  float r_f = fputil::sqrt<float>(s_f);

  // Bit-extract exact y_hat = r_f * 2^23 in [2^23, 2^24].
  uint32_t r_bits = cpp::bit_cast<uint32_t>(r_f);
  uint32_t r_mant = (1U << 23) | (r_bits & 0x7F'FFFFU);
  unsigned r_exp_inc = (r_bits >> 23) - 127U;
  uint32_t y_hat = r_mant << r_exp_inc;

  uint32_t y = (root_msb == 24)
                   ? (y_hat << 1)
                   : (y_hat >> static_cast<unsigned>(23 - root_msb));

  // Exact signed 32-bit residual adjustment (|y - floor(sqrt(sum))| <= 4).
  int32_t rem = static_cast<int32_t>(static_cast<uint32_t>(sum) - y * y);
  // (y - 1)^2 = y^2 - (2 * y - 1)
  while (rem < 0) {
    rem += static_cast<int32_t>((y << 1) - 1U);
    --y;
  }
  // (y + 1)^2 = y^2 + (2 * y + 1)
  while (rem >= static_cast<int32_t>((y << 1) + 1U)) {
    rem -= static_cast<int32_t>((y << 1) + 1U);
    ++y;
  }
  return {y, static_cast<uint32_t>(rem)};
}

LIBC_NOINLINE LIBC_COLD LIBC_INLINE float hypotf_special(float x, float y) {
  using FPBits = fputil::FPBits<float>;
  FPBits x_bits(x);
  FPBits y_bits(y);
  if (x_bits.is_signaling_nan() || y_bits.is_signaling_nan()) {
    fputil::raise_except_if_required(FE_INVALID);
    return FPBits::quiet_nan().get_val();
  }
  if (x_bits.is_inf() || y_bits.is_inf())
    return FPBits::inf().get_val();
  return x_bits.is_nan() ? x : y;
}

// Exact 50-bit integer-aligned path for ordered finite magnitudes
// a_abs >= b_abs > 0 with a_exp == 0 or a_exp - b_exp < 13.
#ifndef LIBC_MATH_HAS_SMALL_TABLES
LIBC_NOINLINE LIBC_COLD
#endif // !LIBC_MATH_HAS_SMALL_TABLES
    LIBC_INLINE float hypotf_exact_ordered(uint32_t a_abs, uint32_t b_abs) {
  constexpr uint32_t FRAC_MASK = 0x007F'FFFFU;
  constexpr uint32_t ONE = 1U << 24;

  uint32_t a_exp = a_abs >> 23;
  uint32_t b_exp = b_abs >> 23;

  // Shift significands left by 1 bit to include the half-ULP rounding bit.
  uint32_t a_mant = (a_abs & FRAC_MASK) << 1;
  uint32_t b_mant = (b_abs & FRAC_MASK) << 1;
  uint32_t out_exp = a_exp;

  int root_msb = 24;
  uint32_t a_exp_eff = a_exp;
  uint32_t b_exp_eff = b_exp;
  if (a_exp != 0) {
    a_mant |= ONE;
  } else {
    root_msb = 31 - cpp::countl_zero(a_mant);
    a_exp_eff = 1U;
  }
  if (b_exp != 0)
    b_mant |= ONE;
  else
    b_exp_eff = 1U;

  uint64_t a_sq = static_cast<uint64_t>(a_mant) * a_mant;
  uint64_t b_sq = static_cast<uint64_t>(b_mant) * b_mant;
  unsigned shift = 2U * (a_exp_eff - b_exp_eff);
  uint64_t b_shifted = b_sq >> shift;
  bool sticky_bits = (b_shifted << shift) != b_sq;
  uint64_t sum = a_sq + b_shifted;

  if (sum >= (1ULL << static_cast<unsigned>(2 * root_msb + 2))) {
    if (LIBC_LIKELY(out_exp != 0)) {
      sticky_bits = sticky_bits || ((sum & 3ULL) != 0);
      sum >>= 2;
      ++out_exp;
      if (LIBC_UNLIKELY(out_exp >= 0xFFU))
        return fputil::set_overflow<float>();
    } else {
      ++root_msb;
    }
  }

  auto [y_root, rem] = isqrt_u50(sum, root_msb);

  bool round_bit = (y_root & 1U) != 0;
  bool rem_nonzero = sticky_bits || (rem != 0);

  if (y_root >= ONE) {
    y_root -= ONE;
    if (out_exp == 0)
      out_exp = 1U;
  }

#ifndef LIBC_MATH_HAS_NO_EXCEPT
  if (LIBC_UNLIKELY(out_exp == 0 && (round_bit || rem_nonzero))) {
    bool underflow = true;
    // IEEE 754 after-rounding tininess at min_normal = 2^-126 = 2^24 * 2^-150:
    // When out_exp == 0, both inputs are subnormal and y_root < ONE = 2^24,
    // where hypotf(a, b) = sqrt(sum) * 2^-150 < min_normal.
    // - If y_root <= 2^24 - 2, unbounded 24-bit rounding stays < min_normal.
    // - If y_root == 2^24 - 1, sum = 4 * (a_frac^2 + b_frac^2) = 0 (mod 4)
    //   while (2^24 - 1)^2 = 1 (mod 4), so sqrt(sum) crosses the midpoint
    //   2^24 - 1/2 iff rem >= 2^24 = ONE. Adding 0.75f or 0.25f to 2^24 - 1
    //   carries to 2^24 in the exact rounding modes where unbounded rounding
    //   reaches min_normal.
    if constexpr (fputil::UNDERFLOW_AFTER_ROUNDING) {
      if (y_root == (ONE - 1U)) {
        bool above_mid = rem >= ONE;
#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
        underflow = !above_mid;
#else
        constexpr float MAX_UNB = 0x1.fffffep+23f;
        float tail_unb = above_mid ? 0.75f : 0.25f;
        LIBC_DO_NOT_OPTIMIZE_ROUNDING(tail_unb);
        underflow = (MAX_UNB + tail_unb) < 0x1.0p+24f;
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
      }
    }
    if (underflow)
      fputil::raise_underflow_except_if_required<float>();
  }
#endif // !LIBC_MATH_HAS_NO_EXCEPT

  return fputil::round_from_bits<float, float>(out_exp, y_root >> 1, round_bit,
                                               rem_nonzero);
}

#ifndef LIBC_MATH_HAS_SMALL_TABLES
// Compute rem_hi ~ sum_hi - r_hi^2 where r_hi = sqrt(sum_hi).
// On non-FMA targets, bit_split<12> splits r_hi into two 12-bit parts so
// rh^2, 2 * rh * rl, and rl^2 are all exact in float for all rounding modes,
// and sum_hi - rh^2 and (sum_hi - rh^2) - 2 * rh * rl are exact.
LIBC_ALWAYS_INLINE float sqr_rem_hi(float sum_hi, float r_hi) {
#ifdef LIBC_TARGET_CPU_HAS_FMA_FLOAT
  return fputil::sub_multiply(sum_hi, r_hi, r_hi);
#else
  fputil::FloatFloat rs = fputil::bit_split(r_hi);
  float rh_sq = rs.hi * rs.hi;
  float rh2 = rs.hi + rs.hi;
  float p_hl2 = rh2 * rs.lo;
  float rl_sq = rs.lo * rs.lo;
  float e1 = sum_hi - rh_sq;
  float e2 = e1 - p_hl2;
  return e2 - rl_sq;
#endif // LIBC_TARGET_CPU_HAS_FMA_FLOAT
}
#endif // !LIBC_MATH_HAS_SMALL_TABLES

} // namespace hypotf_float_internal

// Correctly rounded single-precision hypotf(x, y) = sqrt(x^2 + y^2) for targets
// with hardware float sqrt and no double sqrt, using a float-float fast pass
// (or exact 50-bit integer alignment under LIBC_MATH_HAS_SMALL_TABLES) without
// double operations or lookup tables.
LIBC_ALWAYS_INLINE float hypotf(float x, float y) {
  using FPBits = fputil::FPBits<float>;

  constexpr uint32_t SIGN_MASK = 1U << 31;
  constexpr uint32_t EXP_INF = 0x7F80'0000U;
  constexpr uint32_t FRAC_MASK = 0x007F'FFFFU;

  uint32_t x_abs = FPBits(x).uintval() & ~SIGN_MASK;
  uint32_t y_abs = FPBits(y).uintval() & ~SIGN_MASK;

  bool x_larger = x_abs >= y_abs;
  uint32_t a_abs = x_larger ? x_abs : y_abs;
  uint32_t b_abs = x_larger ? y_abs : x_abs;

#ifdef LIBC_MATH_HAS_SMALL_TABLES
  if (LIBC_UNLIKELY(a_abs >= EXP_INF))
    return hypotf_float_internal::hypotf_special(x, y);

  if (LIBC_UNLIKELY(b_abs == 0U))
    return FPBits(a_abs).get_val();

  uint32_t a_exp = a_abs >> 23;
  uint32_t b_exp = b_abs >> 23;

  // When a is normal and a_exp - b_exp >= 13 (including subnormal b when
  // a_exp >= 13):
  //   0 < sqrt(a^2 + b^2) - |a| < b^2 / (2 * |a|) < ulp(a) / 4 < ulp(a) / 2.
  if (LIBC_UNLIKELY(a_exp != 0 && (a_exp - b_exp) >= 13U))
    return fputil::round_from_bits<float, float>(a_exp, a_abs & FRAC_MASK,
                                                 false, true);

  return hypotf_float_internal::hypotf_exact_ordered(a_abs, b_abs);
#else
  constexpr uint32_t EXP_GAP_LIMIT = 13U << 23;
  constexpr uint32_t LARGE_EXP_BOUND = (60U + 127U) << 23;
  constexpr uint32_t SMALL_EXP_BOUND_A = (127U - 27U) << 23;
  constexpr uint32_t NORMAL_RANGE = LARGE_EXP_BOUND - SMALL_EXP_BOUND_A;

  float xs = x;
  float ys = y;
  float scale_back = 1.0f;
  bool is_scaled = false;

  // Normal unscaled range: 2^-27 <= |a| < 2^60 and a_abs - b_abs < 13 << 23
  // (which implies |b| >= 2^-40, so all non-zero squares and .lo terms are
  // >= 2^-126 and 0.5f / sum_hi > 2^-122 stay strictly normal with no overflow
  // or underflow).
  if (LIBC_UNLIKELY(a_abs - SMALL_EXP_BOUND_A >= NORMAL_RANGE)) {
    if (a_abs >= EXP_INF)
      return hypotf_float_internal::hypotf_special(x, y);
    if (b_abs == 0U)
      return FPBits(a_abs).get_val();
    if (a_abs < 0x0080'0000U)
      return hypotf_float_internal::hypotf_exact_ordered(a_abs, b_abs);
    if (a_abs - b_abs >= EXP_GAP_LIMIT)
      return fputil::round_from_bits<float, float>(
          a_abs >> 23, a_abs & FRAC_MASK, false, true);
    if (a_abs >= LARGE_EXP_BOUND) {
      // Scale |a| in [2^60, 2^128) down into [2^-8, 2^60).
      xs *= 0x1.0p-68f;
      ys *= 0x1.0p-68f;
      scale_back = 0x1.0p+68f;
      is_scaled = true;
    } else {
      // Scale |a| in [2^-126, 2^-27) up into [2^-40, 2^59), keeping
      // sqrt(xs^2 + ys^2) < sqrt(2) * 2^59 < 2^60 and all non-zero squares and
      // .lo terms >= 2^-126 strictly normal even when b is subnormal.
      xs *= 0x1.0p+86f;
      ys *= 0x1.0p+86f;
      scale_back = 0x1.0p-86f;
      is_scaled = true;
    }
  } else if (LIBC_UNLIKELY(a_abs - b_abs >= EXP_GAP_LIMIT)) {
    if (b_abs == 0U)
      return FPBits(a_abs).get_val();
    return fputil::round_from_bits<float, float>(a_abs >> 23, a_abs & FRAC_MASK,
                                                 false, true);
  }

  // Float-float sum of squares: sum_hi + sum_lo ~ xs^2 + ys^2.
  // Compute sum_hi directly so sqrtf and 0.5f / sum_hi start before max/min.
  fputil::FloatFloat x_sq = fputil::mul_dd</*ACCURATE=*/true>(xs, xs);
  fputil::FloatFloat y_sq = fputil::mul_dd</*ACCURATE=*/true>(ys, ys);
  float sum_hi = x_sq.hi + y_sq.hi;
  float a_sq_hi = (x_sq.hi > y_sq.hi) ? x_sq.hi : y_sq.hi;
  float b_sq_hi = (x_sq.hi > y_sq.hi) ? y_sq.hi : x_sq.hi;
  float f2s_t = sum_hi - a_sq_hi;
  float f2s_lo = b_sq_hi - f2s_t;
  float sum_lo_tail = x_sq.lo + y_sq.lo;
  float sum_lo = f2s_lo + sum_lo_tail;

  // Evaluate r_hi = sqrt(sum_hi) and s_inv = 0.5f / sum_hi in parallel:
  //   r_inv = r_hi * s_inv ~ 1 / (2 * r_hi)
  //   num_lo ~ (sum_hi - r_hi^2) + sum_lo
  //   r_lo ~ num_lo * r_inv
  // Directed-rounding error analysis for all four rounding modes (FMA and
  // non-FMA, u = 2^-23; sum_hi + sum_lo error <= 3.5 * u^2 * sum_hi is
  // included in num_lo):
  //   - Taylor remainder:      <=  2.00 * u^2 * r_hi
  //   - num_lo / (2 * r_hi):   <=  4.75 * u^2 * r_hi
  //   - r_inv * num_lo error:  <= 10.00 * u^2 * r_hi
  //   - Ziv addition rounding: <=  2.10 * u^2 * r_hi
  // Total relative error <= 18.85 * 2^-46 < 2^-41 = 32 * 2^-46.
  float r_hi = fputil::sqrt<float>(sum_hi);
  float s_inv = 0.5f / sum_hi;
  float r_inv = r_hi * s_inv;
  float rem_hi = hypotf_float_internal::sqr_rem_hi(sum_hi, r_hi);
  float num_lo = rem_hi + sum_lo;

  constexpr float ERR = 0x1.0p-41f;
  float err_r = r_hi * ERR;
#ifdef LIBC_TARGET_CPU_HAS_FMA_FLOAT
  float lo_up = fputil::multiply_add(num_lo, r_inv, err_r);
  float lo_dn = fputil::multiply_sub(num_lo, r_inv, err_r);
#else
  float r_lo = num_lo * r_inv;
  float lo_up = r_lo + err_r;
  float lo_dn = r_lo - err_r;
#endif // LIBC_TARGET_CPU_HAS_FMA_FLOAT
  float upper = r_hi + lo_up;
  float lower = r_hi + lo_dn;

  if (LIBC_LIKELY(upper == lower)) {
    if (LIBC_LIKELY(!is_scaled))
      return upper;
    // When scaled down by 2^-68 (scale_back = 2^68), upper * 2^68 overflows
    // in the active rounding mode iff upper >= 2^60 (scaled-up values satisfy
    // upper < sqrt(2) * 2^59 < 2^60).
    if (LIBC_UNLIKELY(upper >= 0x1.0p+60f))
      return fputil::set_overflow<float>();
    return upper * scale_back;
  }

  return hypotf_float_internal::hypotf_exact_ordered(a_abs, b_abs);
#endif // LIBC_MATH_HAS_SMALL_TABLES
}

} // namespace float_eval
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF_FLOAT_EVAL_H
