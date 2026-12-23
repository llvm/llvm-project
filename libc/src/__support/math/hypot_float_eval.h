//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Hardware single-precision implementation of double-precision hypot.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_HYPOT_FLOAT_EVAL_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_HYPOT_FLOAT_EVAL_H

#include "src/__support/CPP/bit.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/except_value_utils.h"
#include "src/__support/FPUtil/sqrt.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/hypot_utils.h"
#include "src/__support/uint128.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace float_eval {

namespace hypot_float_internal {

// Exact integer square root for sum in
// [2^(2*root_msb), 2^(2*root_msb + 2)), 1 <= root_msb <= 53, initialized from
// hardware float sqrt.
// Returns root = floor(sqrt(sum)) and rem = sum - root^2 without double
// operations, lookup tables, or float-to-integer conversions.
//
// Error analysis for all four IEEE 754 rounding modes:
//   Let:
//     x = x32 * 2^-30 in [1, 4)
//     s_f = trunc24(x) in [1, 4 - 2^-22]
//     r_f = sqrt(s_f) in [1.0f, 2.0f]
//     s_inv_f = 1.0f / s_f in [0.25f, 1.0f]  (issued in parallel with sqrt)
//     r_inv_f = r_f * s_inv_f in [0.5f - 2^-25, 1.0f + 2^-23]
//   Then:
//     0 <= (x - s_f) / x < 2^-23
//     |r_inv_f * sqrt(x) - 1| < 6 * 2^-24.
//   Bit-extracting r_inv_f into Q1.31 gives exact r32 = r_inv_f * 2^31 in
//   [2^30 - 64, 2^31 + 256] (biased exp in {125, 126, 127}). One Q1.31 Newton
//   step yields:
//     |r32 * 2^-31 * sqrt(x) - 1| < 3 * 2^-31.
//   Passing r32 to isqrt_u108_from_rsqrt recovers the exact root.
LIBC_INLINE hypot_internal::ISqrtResult108 isqrt_u108(UInt128 sum,
                                                      int root_msb) {
  uint32_t x32 = hypot_internal::extract_top32_u108(sum, root_msb);

  // Extract top 24 bits of x32 into normal float s_f in [1, 4 - 2^-22].
  bool ge2 = (x32 >> 31) != 0;
  uint32_t s_exp = (127U + (ge2 ? 1U : 0U)) << 23;
  uint32_t s_mant = (x32 >> (ge2 ? 8U : 7U)) & 0x7F'FFFFU;
  float s_f = cpp::bit_cast<float>(s_exp | s_mant);
  float r_f = fputil::sqrt<float>(s_f);
  float s_inv_f = 1.0f / s_f;
  float r_inv_f = r_f * s_inv_f;

  // Bit-extract r32 = r_inv_f * 2^31 (biased exp in {125, 126, 127}).
  uint32_t ri_bits = cpp::bit_cast<uint32_t>(r_inv_f);
  uint32_t ri_mant = (1U << 23) | (ri_bits & 0x7F'FFFFU);
  uint32_t r32 = ri_mant << ((ri_bits >> 23) - 119U);

  // Refine seed to relative error < 3 * 2^-31 via one Q1.31 Newton step.
  r32 = hypot_internal::rsqrt_q31_step(x32, r32);

  return hypot_internal::isqrt_u108_from_rsqrt(sum, root_msb, x32, r32);
}

// Exact 108-bit integer-aligned path shared by the fast-pass Ziv fallback and
// non-normal inputs (and inlined directly under LIBC_MATH_HAS_SMALL_TABLES).
#ifndef LIBC_MATH_HAS_SMALL_TABLES
LIBC_NOINLINE LIBC_COLD
#endif // !LIBC_MATH_HAS_SMALL_TABLES
    LIBC_INLINE double hypot_exact_ordered(uint64_t a_abs, uint64_t b_abs) {
  constexpr uint64_t ONE = 1ULL << 53;

  hypot_internal::AlignedSum108 aligned =
      hypot_internal::align_sum_u108(a_abs, b_abs);
  if (LIBC_UNLIKELY(aligned.overflow))
    return fputil::set_overflow<double, float>();

  auto [y_root, rem] = isqrt_u108(aligned.sum, aligned.root_msb);

  bool round_bit = (y_root & 1ULL) != 0;
  bool rem_nonzero = aligned.sticky_bits || (rem != 0);
  uint16_t out_exp = aligned.out_exp;

  if (y_root >= ONE) {
    y_root -= ONE;
    if (out_exp == 0)
      out_exp = 1U;
  }

#ifndef LIBC_MATH_HAS_NO_EXCEPT
  if (LIBC_UNLIKELY(out_exp == 0 && (round_bit || rem_nonzero))) {
    bool underflow = true;
    // IEEE 754 after-rounding tininess at min_normal = 2^-1022 = 2^53 *
    // 2^-1075:
    // - If y_root <= 2^53 - 2, unbounded 53-bit rounding stays < min_normal.
    // - If y_root == 2^53 - 1, sum = 4 * (a_frac^2 + b_frac^2) = 0 (mod 4)
    //   while (2^53 - 1)^2 = 1 (mod 4), so sqrt(sum) crosses the midpoint
    //   2^53 - 1/2 iff rem >= 2^53 = ONE. Adding 0.75f or 0.25f to 2^24 - 1
    //   carries to 2^24 in the exact rounding modes where unbounded rounding
    //   reaches min_normal.
    if constexpr (fputil::UNDERFLOW_AFTER_ROUNDING) {
      if (y_root == (ONE - 1ULL)) {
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

  return fputil::round_from_bits<double, float>(out_exp, y_root >> 1, round_bit,
                                                rem_nonzero);
}

#ifndef LIBC_MATH_HAS_SMALL_TABLES
LIBC_NOINLINE LIBC_COLD LIBC_INLINE double
hypot_non_normal(double x, double y, uint64_t a_abs, uint64_t b_abs) {
  using FPBits = fputil::FPBits<double>;
  constexpr uint64_t EXP_INF = 0x7FFULL << 52;
  constexpr uint64_t FRAC_MASK = (1ULL << 52) - 1ULL;

  if (a_abs >= EXP_INF)
    return hypot_internal::hypot_special(x, y);

  if (b_abs == 0ULL)
    return FPBits(a_abs).get_val();

  uint16_t a_exp = static_cast<uint16_t>(a_abs >> 52);
  if (a_exp >= 28U)
    return fputil::round_from_bits<double, float>(a_exp, a_abs & FRAC_MASK,
                                                  false, true);

  return hypot_exact_ordered(a_abs, b_abs);
}
#endif // !LIBC_MATH_HAS_SMALL_TABLES

} // namespace hypot_float_internal

// Correctly rounded double-precision hypot(x, y) = sqrt(x^2 + y^2) for targets
// with hardware float sqrt and no double sqrt, using a float-seeded two-step
// Q48.16 Newton fast pass (or exact 108-bit alignment under
// LIBC_MATH_HAS_SMALL_TABLES) without double operations or lookup tables.
LIBC_ALWAYS_INLINE double hypot(double x, double y) {
  using FPBits = fputil::FPBits<double>;

  constexpr uint64_t SIGN_MASK = 1ULL << 63;
  constexpr uint64_t EXP_INF = 0x7FFULL << 52;
  constexpr uint64_t FRAC_MASK = (1ULL << 52) - 1ULL;

  uint64_t x_abs = FPBits(x).uintval() & ~SIGN_MASK;
  uint64_t y_abs = FPBits(y).uintval() & ~SIGN_MASK;

  bool x_larger = x_abs >= y_abs;
  uint64_t a_abs = x_larger ? x_abs : y_abs;
  uint64_t b_abs = x_larger ? y_abs : x_abs;

#ifdef LIBC_MATH_HAS_SMALL_TABLES
  if (LIBC_UNLIKELY(a_abs >= EXP_INF))
    return hypot_internal::hypot_special(x, y);

  if (LIBC_UNLIKELY(b_abs == 0ULL))
    return FPBits(a_abs).get_val();

  uint16_t a_exp = static_cast<uint16_t>(a_abs >> 52);
  uint16_t b_exp = static_cast<uint16_t>(b_abs >> 52);

  // When a is normal and a_exp - b_exp >= 28 (including subnormal b when
  // a_exp >= 28):
  //   0 < sqrt(a^2 + b^2) - |a| < b^2 / (2 * |a|) < ulp(a) / 8 < ulp(a) / 2.
  if (LIBC_UNLIKELY(a_exp != 0 && static_cast<unsigned>(a_exp - b_exp) >= 28U))
    return fputil::round_from_bits<double, float>(a_exp, a_abs & FRAC_MASK,
                                                  false, true);

  return hypot_float_internal::hypot_exact_ordered(a_abs, b_abs);
#else
  constexpr uint64_t IMPLICIT = 1ULL << 52;

  if (LIBC_UNLIKELY(a_abs >= EXP_INF || b_abs < IMPLICIT))
    return hypot_float_internal::hypot_non_normal(x, y, a_abs, b_abs);

  uint32_t a_exp = static_cast<uint32_t>(a_abs >> 52);
  uint32_t b_exp = static_cast<uint32_t>(b_abs >> 52);
  unsigned exp_diff = a_exp - b_exp;

  // When a is normal and a_exp - b_exp >= 28:
  //   0 < sqrt(a^2 + b^2) - |a| < b^2 / (2 * |a|) < ulp(a) / 8 < ulp(a) / 2.
  if (LIBC_UNLIKELY(exp_diff >= 28U))
    return fputil::round_from_bits<double, float>(a_exp, a_abs & FRAC_MASK,
                                                  false, true);

  uint64_t a_sig = (a_abs & FRAC_MASK) | IMPLICIT;
  uint64_t b_sig = (b_abs & FRAC_MASK) | IMPLICIT;

  // Compute integer upper-word sum_norm in [2^104, 2^106) satisfying
  //   0 <= S_exact - sum_norm < 1
  //   sqrt(a^2 + b^2) = sqrt(S_exact) * 2^(out_exp - 1023 - 52).
  UInt128 a_sq = static_cast<UInt128>(a_sig) * static_cast<UInt128>(a_sig);
  UInt128 b_sq = static_cast<UInt128>(b_sig) * static_cast<UInt128>(b_sig);
  UInt128 b_hi = b_sq >> (exp_diff << 1);
  UInt128 raw_sum = a_sq + b_hi;
  uint32_t carry = static_cast<uint32_t>(raw_sum >> 106);
  uint32_t out_exp = a_exp + carry;
  UInt128 sum_norm = carry ? (raw_sum >> 2) : raw_sum;

  // Extract s_f = trunc24(sum_norm * 2^-104) in [1.0f, 4.0f - 2^-22f] and
  // issue sqrt(s_f) and 1.0f / s_f in parallel.
  uint32_t x32 = static_cast<uint32_t>(sum_norm >> 74);
  bool ge2 = (x32 >> 31) != 0;
  uint32_t s_exp = (127U + (ge2 ? 1U : 0U)) << 23;
  uint32_t s_mant = (x32 >> (ge2 ? 8U : 7U)) & 0x7F'FFFFU;
  float s_f = cpp::bit_cast<float>(s_exp | s_mant);

  float r_f = fputil::sqrt<float>(s_f);
  float s_inv_f = 1.0f / s_f;
  float r_inv_f = r_f * s_inv_f;

  fputil::RoundingIncrements incs = fputil::rounding_increments<float>();

  // Extract y0 = r_f * 2^23 in [2^23, 2^24] and r32 = r_inv_f * 2^31
  // (biased exponent of r_inv_f is always in {125, 126, 127}).
  uint32_t r_bits = cpp::bit_cast<uint32_t>(r_f);
  uint32_t y0 = ((1U << 23) | (r_bits & 0x7F'FFFFU)) << ((r_bits >> 23) - 127U);
  // d0 = floor(sum_norm / 2^58) - y0^2, exact in int32_t (|d0| < 2^27).
  int32_t d0 = static_cast<int32_t>(static_cast<uint64_t>(sum_norm >> 58) -
                                    static_cast<uint64_t>(y0) * y0);

  uint32_t ri_bits = cpp::bit_cast<uint32_t>(r_inv_f);
  uint32_t r32 = ((1U << 23) | (ri_bits & 0x7F'FFFFU))
                 << ((ri_bits >> 23) - 119U);

  // Step 1: 42-bit seed y1 = (y0 << 29) + ((d0 * r32) >> 26).
  // Error analysis across all s in [1, 4) and all four rounding modes:
  //   |y1 - sqrt(sum_norm)| <= 317
  //   |sum_norm - y1^2| <= 0.62 * 2^63 < 2^63
  // so d1 = int64_t(uint64_t(sum_norm) - y1 * y1) is exact in 64 bits.
  int64_t delta0 = (static_cast<int64_t>(d0) * static_cast<int64_t>(r32)) >> 26;
  uint64_t y1 =
      (static_cast<uint64_t>(y0) << 29) + static_cast<uint64_t>(delta0);

  // Step 2: Q48.16 fixed-point correction
  //   delta_fixed = ((d1 >> 33) * r32) >> 35 ~ 2^16 * (sqrt(S_exact) - y1).
  // Total Q48.16 error across all s in [1, 4) and all four rounding modes is
  // strictly < 7.85 (out of 2^15 = 32768 per half-ULP).
  int64_t d1 = static_cast<int64_t>(static_cast<uint64_t>(sum_norm) - y1 * y1);
  int32_t d1_top = static_cast<int32_t>(d1 >> 33);
  int64_t delta_fixed =
      (static_cast<int64_t>(d1_top) * static_cast<int64_t>(r32)) >> 35;

  // Ziv's rounding test on the 15 fractional bits below round_bit (bit 15).
  // Rejecting [-16, +15] around any multiple of 2^15 covers the < 7.85 bound
  // and passes with probability > 1 - 2^-10.
  uint32_t frac15 = (static_cast<uint32_t>(delta_fixed) + 16U) & 0x7FFFU;
  if (LIBC_UNLIKELY(frac15 < 32U))
    return hypot_float_internal::hypot_exact_ordered(a_abs, b_abs);

  if (LIBC_UNLIKELY(out_exp >= 0x7FFU))
    return fputil::set_overflow<double, float>();

  int64_t delta_int = delta_fixed >> 16;
  uint64_t y_root = y1 + static_cast<uint64_t>(delta_int);
  if (LIBC_UNLIKELY((y_root >> 52) != 1ULL))
    return hypot_float_internal::hypot_exact_ordered(a_abs, b_abs);

  uint32_t round_bit_u = (static_cast<uint32_t>(delta_fixed) >> 15) & 1U;
  uint32_t inc = incs.inc0 | (round_bit_u & incs.inc1);
  uint64_t res_u =
      ((static_cast<uint64_t>(out_exp) << 52) | (y_root - IMPLICIT)) + inc;
  if (LIBC_UNLIKELY(res_u >= EXP_INF))
    return fputil::set_overflow<double, float>();
  return FPBits(res_u).get_val();
#endif // LIBC_MATH_HAS_SMALL_TABLES
}

} // namespace float_eval
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_HYPOT_FLOAT_EVAL_H
