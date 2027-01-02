//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Hardware single-precision implementation of hypotf80.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF80_FLOAT_EVAL_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF80_FLOAT_EVAL_H

#include "src/__support/CPP/bit.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/except_value_utils.h"
#include "src/__support/FPUtil/float80.h"
#include "src/__support/FPUtil/sqrt.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/hypotf80_utils.h"
#include "src/__support/uint128.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace float_eval {

namespace hypotf80_float_internal {

using fputil::Float80;

// Exact integer square root for:
//   S = s_hi * 2^128 + s_lo in [2^(2*root_msb), 2^(2*root_msb + 2))
// with 1 <= root_msb <= 64, initialized from hardware float sqrt.
// Returns root = floor(sqrt(S)) and rem = S - root^2 without double
// operations, lookup tables, or float-to-integer conversions.
//
// Error analysis for all four IEEE 754 rounding modes:
//   Let:
//     s_top = floor(S / 2^(2 * root_msb - 62)) in [2^62, 2^64)
//     x = s_top * 2^-62 in [1, 4)
//     s_f = trunc24(x) in [1, 4 - 2^-22]
//   Then 0 <= (x - s_f) / x < 2^-23, so for all four rounding modes:
//     r_f = sqrt(s_f) in [1.0f, 2.0f]
//     s_inv_f = 1.0f / s_f in [0.25f, 1.0f]  (issued in parallel with sqrt)
//     r_inv_f = r_f * s_inv_f in [0.5f - 2^-25, 1.0f + 2^-23]
//     |r_inv_f * sqrt(x) - 1| < 6 * 2^-24.
//   Bit-extracting r_inv_f into Q1.31 gives exact r32 = r_inv_f * 2^31 in
//   [2^30 - 64, 2^31 + 256] (biased exp in {125, 126, 127}). One Q1.63 Newton
//   step yields r64 = r * 2^63 with:
//     |r * sqrt(x) - 1| < 2^-42.
//   With y1_hat = floor(s_top * r64 / 2^64) ~ sqrt(x) * 2^61:
//   - For root_msb <= 38:
//       y = y1_hat >> (61 - root_msb)
//       |y - floor(sqrt(S))| <= 2.
//   - For 39 <= root_msb <= 64:
//       |y1 - sqrt(S)| < 2^(root_msb - 41)
//       |d1| = |S - y1^2| < 2^(2 * root_msb - 39) <= 2^89 < 2^127
//       |d1_top| = |d1 >> (root_msb - 16)| < 2^(root_msb - 23) <= 2^41 < 2^63
//     Setting delta1 = (d1_top * r64) >> 80 gives:
//       |y - sqrt(S)| < 1 + 2^-15
//       |y - floor(sqrt(S))| <= 2.
LIBC_INLINE hypotf80_internal::ISqrtResult130
isqrt_u130(uint64_t s_hi, UInt128 s_lo, int root_msb) {
  uint64_t s_top = hypotf80_internal::extract_top64_u130(s_hi, s_lo, root_msb);

  // Extract top 24 bits of s_top into normal float s_f in [1, 4 - 2^-22].
  bool ge2 = (s_top >> 63) != 0;
  uint32_t s_exp = (127U + (ge2 ? 1U : 0U)) << 23;
  uint32_t s_mant =
      static_cast<uint32_t>(s_top >> (ge2 ? 40U : 39U)) & 0x7F'FFFFU;
  float s_f = cpp::bit_cast<float>(s_exp | s_mant);
  float r_f = fputil::sqrt<float>(s_f);
  float s_inv_f = 1.0f / s_f;
  float r_inv_f = r_f * s_inv_f;

  // Bit-extract r32 = r_inv_f * 2^31 (biased exp in {125, 126, 127}).
  uint32_t ri_bits = cpp::bit_cast<uint32_t>(r_inv_f);
  uint32_t ri_mant = (1U << 23) | (ri_bits & 0x7F'FFFFU);
  uint32_t r32 = ri_mant << ((ri_bits >> 23) - 119U);

  // Refine seed to relative error < 2^-42 via one Q1.63 Newton step.
  uint64_t r64 = hypotf80_internal::rsqrt_q63_step(s_top, r32);
  // y1_hat ~ sqrt(x) * 2^61 in [2^61, 2^62]
  uint64_t y1_hat = hypotf80_internal::mul_hi_u64(s_top, r64);

  UInt128 y{};
  if (root_msb <= 38) {
    y = static_cast<UInt128>(y1_hat >> static_cast<unsigned>(61 - root_msb));
  } else {
    UInt128 y1 = (root_msb >= 61)
                     ? (static_cast<UInt128>(y1_hat)
                        << static_cast<unsigned>(root_msb - 61))
                     : static_cast<UInt128>(
                           y1_hat >> static_cast<unsigned>(61 - root_msb));
    // d1 = S - y1^2 (exact in Int128 since |d1| < 2^89 < 2^127)
    Int128 d1 = static_cast<Int128>(s_lo - y1 * y1);
    int64_t d1_top =
        static_cast<int64_t>(d1 >> static_cast<unsigned>(root_msb - 16));
    // delta1 ~ d1 / (2 * sqrt(S)) = d1 * r64 / 2^(64 + root_msb)
    //        = d1_top * r64 / 2^80
    int64_t delta1 = static_cast<int64_t>(
        (static_cast<Int128>(d1_top) * static_cast<Int128>(r64)) >> 80);
    y = static_cast<UInt128>(static_cast<Int128>(y1) +
                             static_cast<Int128>(delta1));
  }

  // Exact signed 128-bit residual adjustment (|y - floor(sqrt(S))| <= 2).
  Int128 rem = static_cast<Int128>(s_lo - y * y);
  while (rem < 0) {
    rem += static_cast<Int128>((y << 1) - 1);
    --y;
  }
  while (rem >= static_cast<Int128>((y << 1) + 1)) {
    rem -= static_cast<Int128>((y << 1) + 1);
    ++y;
  }
  return {y, static_cast<UInt128>(rem)};
}

// Exact 130-bit path shared by the fast-pass Ziv fallback and non-normal
// inputs (and inlined directly under LIBC_MATH_HAS_SMALL_TABLES).
#ifndef LIBC_MATH_HAS_SMALL_TABLES
LIBC_NOINLINE LIBC_COLD
#endif // !LIBC_MATH_HAS_SMALL_TABLES
    LIBC_INLINE Float80 hypotf80_exact_ordered(uint16_t a_exp, uint64_t a_sig,
                                               uint16_t b_exp, uint64_t b_sig) {
  hypotf80_internal::AlignedSum130 aligned =
      hypotf80_internal::align_sum_u130(a_exp, a_sig, b_exp, b_sig);
  if (LIBC_UNLIKELY(aligned.overflow))
    return fputil::set_overflow<Float80, float>();

  auto [y_root, rem] = isqrt_u130(aligned.s_hi, aligned.s_lo, aligned.root_msb);

  bool round_bit = (static_cast<uint64_t>(y_root) & 1ULL) != 0;
  bool rem_nonzero = aligned.sticky_bits || (rem != 0);
  uint64_t sig = static_cast<uint64_t>(y_root >> 1);
  uint16_t out_exp = aligned.out_exp;
  if (out_exp == 0 && (sig >> 63) != 0)
    out_exp = 1;

#ifndef LIBC_MATH_HAS_NO_EXCEPT
  if (LIBC_UNLIKELY(out_exp == 0 && (round_bit || rem_nonzero))) {
    bool underflow = true;
    // IEEE 754 after-rounding tininess at min_normal = 2^-16382 = 2^64 *
    // 2^-16446:
    // - If y_root <= 2^64 - 2, unbounded 64-bit rounding stays < min_normal.
    // - If y_root == 2^64 - 1, S = 4 * (a_sq + b_sq) = 0 (mod 4) while
    //   (2^64 - 1)^2 = 1 (mod 4), so sqrt(S) crosses the midpoint 2^64 - 1/2
    //   iff rem >= 2^64. Adding 0.75f or 0.25f to 2^24 - 1 carries to 2^24 in
    //   the exact rounding modes where unbounded rounding reaches min_normal.
    if constexpr (fputil::UNDERFLOW_AFTER_ROUNDING) {
      if (y_root == ((UInt128(1) << 64) - 1)) {
        bool above_mid = (rem >> 64) != 0;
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

  return fputil::round_from_bits<Float80, float>(out_exp, sig, round_bit,
                                                 rem_nonzero);
}

// Exact handler for non-normal inputs (and all inputs under
// LIBC_MATH_HAS_SMALL_TABLES).
#ifndef LIBC_MATH_HAS_SMALL_TABLES
LIBC_NOINLINE LIBC_COLD
#endif // !LIBC_MATH_HAS_SMALL_TABLES
    LIBC_INLINE Float80 hypotf80_non_normal(Float80 x, Float80 y,
                                            uint16_t x_exp, uint64_t x_sig,
                                            uint16_t y_exp, uint64_t y_sig) {
  bool x_special =
      (x_exp == 0x7FFFU) || (x_exp != 0 && static_cast<int64_t>(x_sig) >= 0);
  bool y_special =
      (y_exp == 0x7FFFU) || (y_exp != 0 && static_cast<int64_t>(y_sig) >= 0);
  if (x_special || y_special)
    return hypotf80_internal::hypotf80_special(x, y);

  // Canonicalize x87 pseudo-denormals (exp == 0 with explicit bit set).
  if (x_exp == 0 && static_cast<int64_t>(x_sig) < 0)
    x_exp = 1;
  if (y_exp == 0 && static_cast<int64_t>(y_sig) < 0)
    y_exp = 1;

  bool x_larger = (x_exp > y_exp) || (x_exp == y_exp && x_sig >= y_sig);
  uint16_t a_exp = x_larger ? x_exp : y_exp;
  uint64_t a_sig = x_larger ? x_sig : y_sig;
  uint16_t b_exp = x_larger ? y_exp : x_exp;
  uint64_t b_sig = x_larger ? y_sig : x_sig;

  if (b_sig == 0)
    return hypotf80_internal::make_f80(a_exp, a_sig);

  if (a_exp != 0 && static_cast<unsigned>(a_exp - b_exp) >= 33U)
    return fputil::round_from_bits<Float80, float>(a_exp, a_sig, false, true);

  return hypotf80_exact_ordered(a_exp, a_sig, b_exp, b_sig);
}

} // namespace hypotf80_float_internal

// Correctly rounded hypotf80(x, y) = sqrt(x^2 + y^2) for targets with hardware
// float sqrt and no double sqrt, using a float sqrt / rsqrt seed overlapped
// with 128-bit upper-word alignment, a Q1.63 refinement + Q42.22 Newton step,
// and Ziv's rounding test (without lookup tables).
LIBC_ALWAYS_INLINE fputil::Float80 hypotf80(fputil::Float80 x,
                                            fputil::Float80 y) {
  using fputil::Float80;
  using FPBits = fputil::FPBits<Float80>;

  FPBits x_bits(x);
  FPBits y_bits(y);
  uint16_t x_exp = static_cast<uint16_t>(x_bits.get_biased_exponent());
  uint16_t y_exp = static_cast<uint16_t>(y_bits.get_biased_exponent());
  uint64_t x_sig = static_cast<uint64_t>(x_bits.get_explicit_mantissa());
  uint64_t y_sig = static_cast<uint64_t>(y_bits.get_explicit_mantissa());

#ifdef LIBC_MATH_HAS_SMALL_TABLES
  return hypotf80_float_internal::hypotf80_non_normal(x, y, x_exp, x_sig, y_exp,
                                                      y_sig);
#else
  bool bad_normal = (static_cast<uint16_t>(x_exp - 1U) >= 0x7FFEU) |
                    (static_cast<uint16_t>(y_exp - 1U) >= 0x7FFEU) |
                    (static_cast<int64_t>(x_sig & y_sig) >= 0);
  if (LIBC_UNLIKELY(bad_normal))
    return hypotf80_float_internal::hypotf80_non_normal(x, y, x_exp, x_sig,
                                                        y_exp, y_sig);

  bool x_ge = x_exp >= y_exp;
  uint16_t a_exp = x_ge ? x_exp : y_exp;
  uint64_t a_sig = x_ge ? x_sig : y_sig;
  uint16_t b_exp = x_ge ? y_exp : x_exp;
  uint64_t b_sig = x_ge ? y_sig : x_sig;

  // When a is normal and a_exp - b_exp >= 33:
  //   0 < sqrt(a^2 + b^2) - |a| < b^2 / (2 * |a|) < ulp(a) / 4 < ulp(a) / 2.
  unsigned exp_diff = static_cast<unsigned>(a_exp - b_exp);
  if (LIBC_UNLIKELY(exp_diff >= 33U))
    return fputil::round_from_bits<Float80, float>(a_exp, a_sig, false, true);

  // Compute float sqrt(s_f) and 1.0f / s_f in parallel with 128-bit sum_hi:
  //   fa = trunc24(a_sig * 2^-63) in [1, 2)
  //   fb = trunc24(b_sig * 2^(-63 - exp_diff)) in [2^-32, 2)
  uint32_t fa_bits = static_cast<uint32_t>(a_sig >> 40) + (126U << 23);
  uint32_t fb_bits =
      static_cast<uint32_t>(b_sig >> 40) + ((126U - exp_diff) << 23);
  float fa = cpp::bit_cast<float>(fa_bits);
  float fb = cpp::bit_cast<float>(fb_bits);
  float p_f = fa * fa;
  float q_f = fb * fb;
  float s_f = p_f + q_f;
  float r_f = fputil::sqrt<float>(s_f);
  float s_inv_f = 1.0f / s_f;
  float r_inv_f = r_f * s_inv_f;

  // Compute exact 128-bit upper-word sum sum_hi in [2^126, 2^128).
  UInt128 a_sq = static_cast<UInt128>(a_sig) * static_cast<UInt128>(a_sig);
  UInt128 b_sq = static_cast<UInt128>(b_sig) * static_cast<UInt128>(b_sig);
  unsigned shift = exp_diff << 1;
  UInt128 b_hi = b_sq >> shift;
  UInt128 raw_sum = a_sq + b_hi;
  uint64_t carry_u = (raw_sum < a_sq) ? 1ULL : 0ULL;
  uint16_t out_exp =
      static_cast<uint16_t>(a_exp + static_cast<uint16_t>(carry_u));
  UInt128 sum_hi = carry_u ? ((UInt128(1) << 126) | (raw_sum >> 2)) : raw_sum;

  // fa in [1, 2) and fb in [2^-32, 2) imply s = fa^2 + fb^2 in (1, 8), where
  // fa^2 + fb^2 = 4 has no dyadic solution and sqrt(2) is irrational, so
  // earlier FP ops already raise FE_INEXACT in RN-only mode.
  fputil::RoundingIncrements incs =
      fputil::rounding_increments<float, /*RaiseInexact=*/false>();

  // Extract Q1.31 r32 = r_inv_f * 2^(31 + carry), with
  // |r_inv_f * sqrt(s) - 1| < 5.3 * 2^-23 in all four rounding modes.
  uint32_t ri_bits = cpp::bit_cast<uint32_t>(r_inv_f);
  int ri_sh = static_cast<int>(ri_bits >> 23) + static_cast<int>(carry_u) - 119;
  if (LIBC_UNLIKELY(static_cast<unsigned>(ri_sh - 6) > 2U))
    return hypotf80_float_internal::hypotf80_exact_ordered(a_exp, a_sig, b_exp,
                                                           b_sig);
  uint32_t ri_mant = (1U << 23) | (ri_bits & 0x7F'FFFFU);
  uint32_t r32 = ri_mant << static_cast<unsigned>(ri_sh);

  // Refine r32 to |r64 * sqrt(s) / 2^63 - 1| < 2^-40.6 via one Q1.63 step,
  // form 40-bit seed y1 = floor(s_top * r64 / 2^64) << 2, and apply one
  // Q42.22 fixed-point Newton step:
  //   d1 = sum_hi - y1^2  (|d1| < 2^89 < 2^127)
  //   d1_top = int64_t(d1 >> 40)  (|d1_top| < 2^49)
  //   delta_fixed = floor((d1_top * (r64 >> 1)) / 2^64)
  // Error analysis for all four IEEE 754 rounding modes:
  //   - quadratic remainder:  [-28, 0]
  //   - r64 relative error:   [-28, +28]
  //   - d1 >> 40 + floor>>64: [0, +1.25]
  // Hence:
  //   -56 < 2^22 * (sqrt(sum_hi + sum_lo * 2^-128) - y1) - delta_fixed < +30.
  uint64_t s_top = static_cast<uint64_t>(sum_hi >> 64);
  uint64_t r64 = hypotf80_internal::rsqrt_q63_step(s_top, r32);
  uint64_t y1_hat = hypotf80_internal::mul_hi_u64(s_top, r64);
  uint64_t y1 = y1_hat << 2;
  UInt128 y1_sq = static_cast<UInt128>(y1) * static_cast<UInt128>(y1);
  Int128 d1 = static_cast<Int128>(sum_hi - y1_sq);
  int64_t d1_top = static_cast<int64_t>(d1 >> 40);
  int64_t r63 = static_cast<int64_t>(r64 >> 1);
  int64_t delta_fixed = static_cast<int64_t>(
      (static_cast<Int128>(d1_top) * static_cast<Int128>(r63)) >> 64);

  // Ziv's rounding test on the 21 fractional bits below round_bit (bit 21).
  // Rejecting [-64, +63] around any multiple of 2^21 covers (-56, +30) and
  // passes with probability > 1 - 2^-14. Also reject y1_hat >= 2^62 (which
  // wraps y1 = y1_hat << 2).
  uint32_t frac21 = (static_cast<uint32_t>(delta_fixed) + 64U) & 0x1F'FFFFU;
  if (LIBC_UNLIKELY(frac21 < 128U || (y1_hat >> 62) != 0))
    return hypotf80_float_internal::hypotf80_exact_ordered(a_exp, a_sig, b_exp,
                                                           b_sig);

  if (LIBC_UNLIKELY(out_exp >= 0x7FFFU))
    return fputil::set_overflow<Float80, float>();

  int64_t delta_int = delta_fixed >> 22;
  uint64_t y_root = y1 + static_cast<uint64_t>(delta_int);
  if (LIBC_UNLIKELY(static_cast<int64_t>(y_root) >= 0))
    return hypotf80_float_internal::hypotf80_exact_ordered(a_exp, a_sig, b_exp,
                                                           b_sig);

  uint32_t round_bit_u = (static_cast<uint32_t>(delta_fixed) >> 21) & 1U;
  uint32_t inc = incs.inc0 | (round_bit_u & incs.inc1);
  uint64_t new_sig = y_root + inc;
  if (LIBC_UNLIKELY(new_sig == 0)) {
    ++out_exp;
    new_sig = 1ULL << 63;
    if (LIBC_UNLIKELY(out_exp >= 0x7FFFU))
      return fputil::set_overflow<Float80, float>();
  }
  return hypotf80_internal::make_f80(out_exp, new_sig);
#endif // LIBC_MATH_HAS_SMALL_TABLES
}

} // namespace float_eval
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF80_FLOAT_EVAL_H
