//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Integer-only implementation of hypotf80.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF80_INTEGER_EVAL_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF80_INTEGER_EVAL_H

#include "hdr/fenv_macros.h"
#include "src/__support/CPP/type_traits.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/except_value_utils.h"
#include "src/__support/FPUtil/float80.h"
#include "src/__support/FPUtil/rounding_mode.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/hypotf80_utils.h"
#include "src/__support/uint128.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace integer_eval {

namespace hypotf80_integer_internal {

using fputil::Float80;

// Integer Newton square root for:
//   S = s_hi * 2^128 + s_lo in [2^(2*root_msb), 2^(2*root_msb + 2))
// with 1 <= root_msb <= 64.
// Returns root = floor(sqrt(S)) and rem = S - root^2.
//
// Error analysis:
//   Let:
//     s_top = floor(S / 2^(2 * root_msb - 62)) in [2^62, 2^64)
//     x = s_top * 2^-62 in [1, 4)
//   rsqrt_q63(s_top) yields r64 = r * 2^63 with |r * sqrt(x) - 1| < 2^-57.2.
//   With y1_hat = floor(s_top * r64 / 2^64) ~ sqrt(x) * 2^61:
//   - For root_msb <= 57:
//       y = y1_hat >> (61 - root_msb)
//       |y - sqrt(S)| < 2.8  (|y - floor(sqrt(S))| <= 3).
//   - For 58 <= root_msb <= 64:
//       |y1 - sqrt(S)| < 2^(root_msb - 56)
//       |d1| = |S - y1^2| < 2^(2 * root_msb - 54) <= 2^74 < 2^127
//       |d1_top| = |d1 >> (root_msb - 20)| < 2^(root_msb - 34) <= 2^30 < 2^63
//     Setting delta1 = (d1_top * r64) >> 84 gives:
//       |y - sqrt(S)| < 1 + 2^-19
//       |y - floor(sqrt(S))| <= 2.
LIBC_INLINE constexpr hypotf80_internal::ISqrtResult130
isqrt_u130(uint64_t s_hi, UInt128 s_lo, int root_msb) {
  uint64_t s_top = hypotf80_internal::extract_top64_u130(s_hi, s_lo, root_msb);

  uint64_t r64 = hypotf80_internal::rsqrt_q63(s_top);
  // y1_hat ~ sqrt(x) * 2^61 in [2^61, 2^62]
  uint64_t y1_hat = hypotf80_internal::mul_hi_u64(s_top, r64);

  UInt128 y{};
  if (root_msb <= 57) {
    y = static_cast<UInt128>(y1_hat >> static_cast<unsigned>(61 - root_msb));
  } else {
    UInt128 y1 = (root_msb >= 61)
                     ? (static_cast<UInt128>(y1_hat)
                        << static_cast<unsigned>(root_msb - 61))
                     : static_cast<UInt128>(
                           y1_hat >> static_cast<unsigned>(61 - root_msb));
    // d1 = S - y1^2 (exact in Int128 since |d1| < 2^74 < 2^127)
    Int128 d1 = static_cast<Int128>(s_lo - y1 * y1);
    int64_t d1_top =
        static_cast<int64_t>(d1 >> static_cast<unsigned>(root_msb - 20));
    // delta1 ~ d1 / (2 * sqrt(S)) = d1 * r64 / 2^(64 + root_msb)
    //        = d1_top * r64 / 2^84
    int64_t delta1 = static_cast<int64_t>(
        (static_cast<Int128>(d1_top) * static_cast<Int128>(r64)) >> 84);
    y = static_cast<UInt128>(static_cast<Int128>(y1) +
                             static_cast<Int128>(delta1));
  }

  // Exact signed 128-bit residual adjustment (|y - floor(sqrt(S))| <= 3).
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
    LIBC_INLINE LIBC_CONSTEXPR_DEFAULT Float80 hypotf80_exact_ordered(
        uint16_t a_exp, uint64_t a_sig, uint16_t b_exp, uint64_t b_sig) {
  hypotf80_internal::AlignedSum130 aligned =
      hypotf80_internal::align_sum_u130(a_exp, a_sig, b_exp, b_sig);
  if (LIBC_UNLIKELY(aligned.overflow))
    return fputil::set_overflow<Float80, void>();

  auto [y_root, rem] = isqrt_u130(aligned.s_hi, aligned.s_lo, aligned.root_msb);

  bool round_bit = (static_cast<uint64_t>(y_root) & 1ULL) != 0;
  bool rem_nonzero = aligned.sticky_bits || (rem != 0);
  uint64_t sig = static_cast<uint64_t>(y_root >> 1);
  uint16_t out_exp = aligned.out_exp;

  if (out_exp == 0 && (sig >> 63) != 0)
    out_exp = 1;

#ifndef LIBC_MATH_HAS_NO_EXCEPT
  if (LIBC_UNLIKELY(!cpp::is_constant_evaluated() && out_exp == 0 &&
                    (round_bit || rem_nonzero))) {
    bool underflow = true;
    // IEEE 754 after-rounding tininess at min_normal = 2^-16382 = 2^64 *
    // 2^-16446:
    // When out_exp == 0, both inputs are subnormal and
    //   hypot(a, b) = sqrt(S) * 2^-16446 < 2^64 * 2^-16446 = min_normal,
    // where 1 unit of y_root equals 1 ULP (2^-16446) of the unbounded-exponent
    // binade [2^-16383, 2^-16382).
    // - If y_root <= 2^64 - 2, unbounded 64-bit rounding stays < min_normal.
    // - If y_root == 2^64 - 1, S = 4 * (a_sq + b_sq) = 0 (mod 4) while
    //   (2^64 - 1)^2 = 1 (mod 4), so rem >= 3 and sqrt(S) lies strictly in
    //   (2^64 - 1, 2^64), crossing the midpoint 2^64 - 1/2 iff rem >= 2^64.
    if constexpr (fputil::UNDERFLOW_AFTER_ROUNDING) {
      if (y_root == ((UInt128(1) << 64) - 1)) {
        bool above_mid = (rem >> 64) != 0;
#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
        underflow = !above_mid;
#else
        int rm = fputil::quick_get_round();
        if (rm == FE_TONEAREST)
          underflow = !above_mid;
        else if (rm == FE_UPWARD)
          underflow = false;
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
      }
    }
    if (underflow)
      fputil::raise_except_if_required(FE_UNDERFLOW | FE_INEXACT);
  }
#endif // !LIBC_MATH_HAS_NO_EXCEPT

  return fputil::round_from_bits<Float80>(out_exp, sig, round_bit, rem_nonzero);
}

// Exact handler for non-normal inputs (and all inputs under
// LIBC_MATH_HAS_SMALL_TABLES).
#ifndef LIBC_MATH_HAS_SMALL_TABLES
LIBC_NOINLINE LIBC_COLD
#endif // !LIBC_MATH_HAS_SMALL_TABLES
    LIBC_INLINE LIBC_CONSTEXPR_DEFAULT Float80
    hypotf80_non_normal(Float80 x, Float80 y, uint16_t x_exp, uint64_t x_sig,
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
    return fputil::round_from_bits<Float80>(a_exp, a_sig, false, true);

  return hypotf80_exact_ordered(a_exp, a_sig, b_exp, b_sig);
}

} // namespace hypotf80_integer_internal

// Integer-only correctly rounded hypotf80(x, y) for all four IEEE 754 rounding
// modes using a 128-bit upper-word sum, Q1.63 integer reciprocal square root,
// a single Q32.32 fixed-point Newton step, and Ziv's rounding test.
LIBC_ALWAYS_INLINE LIBC_CONSTEXPR_DEFAULT fputil::Float80
hypotf80(fputil::Float80 x, fputil::Float80 y) {
  using fputil::Float80;
  using FPBits = fputil::FPBits<Float80>;

  FPBits x_bits(x);
  FPBits y_bits(y);
  uint16_t x_exp = static_cast<uint16_t>(x_bits.get_biased_exponent());
  uint16_t y_exp = static_cast<uint16_t>(y_bits.get_biased_exponent());
  uint64_t x_sig = static_cast<uint64_t>(x_bits.get_explicit_mantissa());
  uint64_t y_sig = static_cast<uint64_t>(y_bits.get_explicit_mantissa());

#ifdef LIBC_MATH_HAS_SMALL_TABLES
  return hypotf80_integer_internal::hypotf80_non_normal(x, y, x_exp, x_sig,
                                                        y_exp, y_sig);
#else
  bool bad_normal = (static_cast<uint16_t>(x_exp - 1U) >= 0x7FFEU) |
                    (static_cast<uint16_t>(y_exp - 1U) >= 0x7FFEU) |
                    (static_cast<int64_t>(x_sig & y_sig) >= 0);
  if (LIBC_UNLIKELY(bad_normal))
    return hypotf80_integer_internal::hypotf80_non_normal(x, y, x_exp, x_sig,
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
    return fputil::round_from_bits<Float80>(a_exp, a_sig, false, true);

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

  // Compute r64 ~ 2^63 / sqrt(s) with |r64 * sqrt(s) / 2^63 - 1| < 2^-57.2,
  // form 57-bit seed y1 = floor(s_top * r64 / 2^64) << 2, and apply one
  // Q32.32 fixed-point Newton step:
  //   d1 = sum_hi - y1^2  (|d1| < 2^72 < 2^127)
  //   d1_top = int64_t(d1 >> 30)  (|d1_top| < 2^42)
  //   delta_fixed = floor((d1_top * (r64 >> 1)) / 2^64)
  // Error analysis:
  //   - quadratic remainder + r64 error: [-10^-5, +10^-5]
  //   - d1 >> 30 + floor >> 64:          [0, +1.25]
  //   - sum_lo * 2^-128 tail:            [0, +2^-32)
  // Hence:
  //   -1 < 2^32 * (sqrt(sum_hi + sum_lo * 2^-128) - y1) - delta_fixed < +2.
  uint64_t s_top = static_cast<uint64_t>(sum_hi >> 64);
  uint64_t r64 = hypotf80_internal::rsqrt_q63(s_top);
  uint64_t y1_hat = hypotf80_internal::mul_hi_u64(s_top, r64);
  uint64_t y1 = y1_hat << 2;
  UInt128 y1_sq = static_cast<UInt128>(y1) * static_cast<UInt128>(y1);
  Int128 d1 = static_cast<Int128>(sum_hi - y1_sq);
  int64_t d1_top = static_cast<int64_t>(d1 >> 30);
  int64_t r63 = static_cast<int64_t>(r64 >> 1);
  int64_t delta_fixed = static_cast<int64_t>(
      (static_cast<Int128>(d1_top) * static_cast<Int128>(r63)) >> 64);

  // Ziv's rounding test on the 31 fractional bits below round_bit (bit 31).
  // Rejecting [-16, +15] around any multiple of 2^31 covers (-1, +2) and
  // passes with probability > 1 - 2^-26. Also reject y1_hat >= 2^62.
  uint32_t frac31 = (static_cast<uint32_t>(delta_fixed) + 16U) & 0x7FFF'FFFFU;
  if (LIBC_UNLIKELY(frac31 < 32U || (y1_hat >> 62) != 0))
    return hypotf80_integer_internal::hypotf80_exact_ordered(a_exp, a_sig,
                                                             b_exp, b_sig);

  if (LIBC_UNLIKELY(out_exp >= 0x7FFFU))
    return fputil::set_overflow<Float80, void>();

  int64_t delta_int = delta_fixed >> 32;
  uint64_t y_root = y1 + static_cast<uint64_t>(delta_int);
  if (LIBC_UNLIKELY(static_cast<int64_t>(y_root) >= 0))
    return hypotf80_integer_internal::hypotf80_exact_ordered(a_exp, a_sig,
                                                             b_exp, b_sig);

  bool round_bit = (static_cast<uint32_t>(delta_fixed) >> 31) != 0U;
  return fputil::round_from_bits<Float80>(out_exp, y_root, round_bit, true);
#endif // LIBC_MATH_HAS_SMALL_TABLES
}

} // namespace integer_eval
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF80_INTEGER_EVAL_H
