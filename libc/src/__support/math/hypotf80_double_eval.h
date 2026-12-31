//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Hardware double-precision implementation of hypotf80.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF80_DOUBLE_EVAL_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF80_DOUBLE_EVAL_H

#include "src/__support/CPP/bit.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/except_value_utils.h"
#include "src/__support/FPUtil/float80.h"
#include "src/__support/FPUtil/multiply_add.h"
#include "src/__support/FPUtil/sqrt.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/macros/properties/cpu_features.h"
#include "src/__support/math/hypotf80_utils.h"
#include "src/__support/uint128.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace double_eval {

namespace hypotf80_double_internal {

using fputil::Float80;

// Extract exact integer y1_hat = r_d * 2^52 from r_d in [1.0, 2.0] without
// floating-point-to-integer conversion instructions.
LIBC_ALWAYS_INLINE uint64_t extract_sqrt_mantissa(double r_d) {
  uint64_t r_bits = cpp::bit_cast<uint64_t>(r_d);
  uint64_t r_mant = (1ULL << 52) | (r_bits & 0x000F'FFFF'FFFF'FFFFULL);
  unsigned r_exp_inc = static_cast<unsigned>((r_bits >> 52) - 1023U);
  return r_mant << r_exp_inc;
}

// Exact integer square root for:
//   S = s_hi * 2^128 + s_lo in [2^(2*root_msb), 2^(2*root_msb + 2))
// with 1 <= root_msb <= 64, initialized from hardware double sqrt.
// Returns root = floor(sqrt(S)) and rem = S - root^2.
//
// Error analysis for all four IEEE 754 rounding modes:
//   Let:
//     s = S * 2^(-2 * root_msb) in [1, 4)
//     s_d = trunc53(s) in [1, 4 - 2^-51]
//   Then 0 <= s - s_d < 2^-51, so:
//     |sqrt(s) - r_d| < (1 + 1 / sqrt(2)) * 2^-52 < 2^-51.
//   Issuing r_d = sqrt(s_d) and s_inv = 1.0 / s_d in parallel yields
//   r_inv = r_d * s_inv with |r_inv * r_d - 1| < 5 * 2^-52, so bit-extracting
//   Q2.62 r62 = r_inv * 2^62 in [2^60, 2^63 - 2^10] is exact and positive.
//   - For root_msb <= 52:
//       y = y1_hat >> (52 - root_msb)
//       |y - floor(sqrt(S))| <= 2.
//   - For 53 <= root_msb <= 64 (shift = root_msb - 52 in [1, 12]):
//       y1 = y1_hat * 2^shift = r_d * 2^root_msb
//       |d1| = |S - y1^2| < 7 * 2^(2 * shift + 52) < 2^127
//       d1_top = int64_t(d1 >> (2 * shift))   (|d1_top| < 7 * 2^52 < 2^63)
//       delta1 = (d1_top * r62) >> (115 - shift)
//     satisfies |sqrt(S) - (y1 + delta1)| < 1 + 2^-35, so
//     |y - floor(sqrt(S))| <= 2 and |S - y^2| < 12 * 2^root_msb < 2^127.
LIBC_INLINE hypotf80_internal::ISqrtResult130
isqrt_u130(uint64_t s_hi, UInt128 s_lo, int root_msb) {
  constexpr uint64_t FRAC52 = (1ULL << 52) - 1ULL;

  uint64_t s_top = hypotf80_internal::extract_top64_u130(s_hi, s_lo, root_msb);
  bool ge2 = (s_top >> 63) != 0;
  uint64_t s_exp = (1023ULL + (ge2 ? 1ULL : 0ULL)) << 52;
  uint64_t s_mant = (s_top >> (ge2 ? 11 : 10)) & FRAC52;
  double s_d = cpp::bit_cast<double>(s_exp | s_mant);
  double r_d = fputil::sqrt<double>(s_d);
  double s_inv = 1.0 / s_d;
  uint64_t y1_hat = extract_sqrt_mantissa(r_d);

  UInt128 y{};
  if (root_msb <= 52) {
    y = static_cast<UInt128>(y1_hat >> static_cast<unsigned>(52 - root_msb));
  } else {
    double r_inv = r_d * s_inv;
    uint64_t ri_bits = cpp::bit_cast<uint64_t>(r_inv);
    unsigned r_shift =
        static_cast<unsigned>(static_cast<int>(ri_bits >> 52) - 1013);
    int64_t r62 =
        static_cast<int64_t>(((1ULL << 52) | (ri_bits & FRAC52)) << r_shift);

    unsigned shift = static_cast<unsigned>(root_msb - 52);
    UInt128 y1 = static_cast<UInt128>(y1_hat) << shift;
    UInt128 y1_sq_lo =
        (static_cast<UInt128>(y1_hat) * static_cast<UInt128>(y1_hat))
        << (2U * shift);
    Int128 d1 = static_cast<Int128>(s_lo - y1_sq_lo);
    int64_t d1_top = static_cast<int64_t>(d1 >> (2U * shift));
    int64_t delta1 = static_cast<int64_t>(
        (static_cast<Int128>(d1_top) * static_cast<Int128>(r62)) >>
        (115U - shift));
    y = static_cast<UInt128>(static_cast<Int128>(y1) +
                             static_cast<Int128>(delta1));
  }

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
// inputs. Assumes finite non-zero inputs with either a_exp >= b_exp,
// a_exp != 0, and a_exp - b_exp <= 32, or a_exp == b_exp == 0 with
// a_sig >= b_sig > 0.
LIBC_NOINLINE LIBC_COLD LIBC_INLINE Float80 hypotf80_exact_ordered(
    uint16_t a_exp, uint64_t a_sig, uint16_t b_exp, uint64_t b_sig) {
  hypotf80_internal::AlignedSum130 aligned =
      hypotf80_internal::align_sum_u130(a_exp, a_sig, b_exp, b_sig);
  if (LIBC_UNLIKELY(aligned.overflow))
    return fputil::set_overflow<Float80, double>();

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
    // When out_exp == 0, both inputs are subnormal and
    //   hypot(a, b) = sqrt(S) * 2^-16446 < 2^64 * 2^-16446 = min_normal,
    // where 1 unit of y_root equals 1 ULP (2^-16446) of the unbounded-exponent
    // binade [2^-16383, 2^-16382).
    // - If y_root <= 2^64 - 2, unbounded 64-bit rounding stays < min_normal.
    // - If y_root == 2^64 - 1, S = 4 * (a_sq + b_sq) = 0 (mod 4) while
    //   (2^64 - 1)^2 = 1 (mod 4), so rem >= 3 and sqrt(S) lies strictly in
    //   (2^64 - 1, 2^64), crossing the midpoint 2^64 - 1/2 iff rem >= 2^64.
    //   Adding 0.75 (rem >= 2^64) or 0.25 (rem < 2^64) to 2^53 - 1 carries to
    //   2^53 in the exact rounding modes where unbounded rounding reaches
    //   min_normal (RN/RU for rem >= 2^64; RU only for rem < 2^64).
    if constexpr (fputil::UNDERFLOW_AFTER_ROUNDING) {
      if (y_root == ((UInt128(1) << 64) - 1)) {
        bool above_mid = (rem >> 64) != 0;
#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
        underflow = !above_mid;
#else
        constexpr double MAX_UNB = 0x1.fffffffffffffp+52;
        double tail_unb = above_mid ? 0.75 : 0.25;
        LIBC_DO_NOT_OPTIMIZE_ROUNDING(tail_unb);
        underflow = (MAX_UNB + tail_unb) < 0x1.0p+53;
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
      }
    }
    if (underflow)
      fputil::raise_underflow_except_if_required<double>();
  }
#endif // !LIBC_MATH_HAS_NO_EXCEPT

  return fputil::round_from_bits<Float80, double>(out_exp, sig, round_bit,
                                                  rem_nonzero);
}

// Cold handler for any input pair where at least one operand is not a
// canonical normal number (Inf, NaN, unnormal, zero, subnormal, or
// pseudo-denormal).
LIBC_NOINLINE LIBC_COLD LIBC_INLINE Float80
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
    return fputil::round_from_bits<Float80, double>(a_exp, a_sig, false, true);

  return hypotf80_exact_ordered(a_exp, a_sig, b_exp, b_sig);
}

} // namespace hypotf80_double_internal

// Correctly rounded hypotf80(x, y) = sqrt(x^2 + y^2) for all four IEEE 754
// rounding modes without x87 instructions or lookup tables:
//   - On targets with hardware double FMA: Double-Double fast pass in double
//     with fused magic-bias Q16.16 extraction and Ziv's rounding test.
//   - Without hardware double FMA: double sqrt / rsqrt seed overlapped with
//     128-bit upper-word alignment, followed by a 96-bit fixed-point Newton
//     step and Ziv's rounding test.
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

  bool bad_normal = (static_cast<uint16_t>(x_exp - 1U) >= 0x7FFEU) |
                    (static_cast<uint16_t>(y_exp - 1U) >= 0x7FFEU) |
                    (static_cast<int64_t>(x_sig & y_sig) >= 0);
  if (LIBC_UNLIKELY(bad_normal))
    return hypotf80_double_internal::hypotf80_non_normal(x, y, x_exp, x_sig,
                                                         y_exp, y_sig);

  // Branchless exponent ordering: a^2 + b^2 is symmetric when x_exp == y_exp,
  // and exp_diff >= 33 implies x_exp != y_exp.
  bool x_ge = x_exp >= y_exp;
  uint16_t a_exp = x_ge ? x_exp : y_exp;
  uint64_t a_sig = x_ge ? x_sig : y_sig;
  uint16_t b_exp = x_ge ? y_exp : x_exp;
  uint64_t b_sig = x_ge ? y_sig : x_sig;

  // When a is normal and a_exp - b_exp >= 33:
  //   0 < sqrt(a^2 + b^2) - |a| < b^2 / (2 * |a|) < ulp(a) / 4 < ulp(a) / 2.
  unsigned exp_diff = static_cast<unsigned>(a_exp - b_exp);
  if (LIBC_UNLIKELY(exp_diff >= 33U))
    return fputil::round_from_bits<Float80, double>(a_exp, a_sig, false, true);

  uint64_t exp_shift = static_cast<uint64_t>(exp_diff) << 52;

#ifdef LIBC_TARGET_CPU_HAS_FMA_DOUBLE
  // Exact split of scaled normal significands into double high (53 bits) and
  // low (11 bits) parts:
  //   a = a_sig * 2^-63 = a_hi + a_lo,       a_hi in [1, 2), a_lo < 2^-52
  //   b = b_sig * 2^(-63 - exp_diff) = b_hi + b_lo
  // Since bit 63 of a_sig and b_sig is 1, adding 1022 << 52 to (sig >> 11)
  // sets the biased exponent without masking.
  double a_hi = cpp::bit_cast<double>((a_sig >> 11) + (1022ULL << 52));
  double b_hi =
      cpp::bit_cast<double>((b_sig >> 11) + ((1022ULL << 52) - exp_shift));

  // s_hi ~ a_hi^2 + b_hi^2 in [1, 8]; issue sqrt and 2^78 / s_hi in parallel.
  double p_hi = a_hi * a_hi;
  double q_hi = b_hi * b_hi;
  double s_hi = p_hi + q_hi;
  double r_hi = fputil::sqrt<double>(s_hi);
  double s_inv = 0x1.0p78 / s_hi;

  // Low sum-of-squares terms computed in parallel with sqrt and division:
  //   a_lo2 = 2 * a_lo in [0, 2^-51)  (exact)
  //   b_lo2 = 2 * b_lo in [0, 2^(-51 - exp_diff))  (exact)
  double a_lo2 =
      cpp::bit_cast<double>((1013ULL << 52) | (a_sig & 0x7FFULL)) - 0x1.0p-10;
  uint64_t b_base = (1013ULL << 52) - exp_shift;
  double b_lo2 = cpp::bit_cast<double>(b_base | (b_sig & 0x7FFULL)) -
                 cpp::bit_cast<double>(b_base);

  // TwoSum error e_pq ~ (p_hi + q_hi) - s_hi (|err| <= 2^-52 * ulp(s_hi) in
  // all four rounding modes).
  double v_ts = s_hi - p_hi;
  double e_p = p_hi - (s_hi - v_ts);
  double e_q = q_hi - v_ts;
  double e_pq = e_p + e_q;

  // p_lo ~ a_hi^2 - p_hi, q_lo ~ b_hi^2 - q_hi, cross ~ 2 * (a_hi*a_lo +
  // b_hi*b_lo)
  double p_lo = fputil::multiply_add(a_hi, a_hi, -p_hi);
  double q_lo = fputil::multiply_add(b_hi, b_hi, -q_hi);
  double b_cross = b_hi * b_lo2;
  double cross = fputil::multiply_add(a_hi, a_lo2, b_cross);
  double pq_lo = p_lo + q_lo;
  double ec = e_pq + cross;
  double s_lo = ec + pq_lo;

  // a_hi in [1, 2) and b_hi in [2^-32, 2) imply s = a_hi^2 + b_hi^2 in (1, 8),
  // where a_hi^2 + b_hi^2 = 4 has no dyadic solution and sqrt(2) is irrational,
  // so earlier FP ops already raise FE_INEXACT in RN-only mode.
  fputil::RoundingIncrements incs =
      fputil::rounding_increments<double, /*RaiseInexact=*/false>();

  // Residual and fused Q16.16 Newton correction:
  //   rem ~ (a^2 + b^2) - r_hi^2
  //   r_inv_78 ~ 2^78 / r_hi = 2^79 / (2 * r_hi)
  //   delta_raw = round(rem * r_inv_78) ~ delta * 2^(16 + exp_inc)
  //   delta_fixed = delta_raw >> exp_inc ~ delta * 2^16
  //
  // Error analysis for all four IEEE 754 rounding modes:
  //   - |delta| < 6 * 2^11 (exp_inc = 0) or < 3 * 2^11 (exp_inc = 1), so
  //     |delta_raw| < 6 * 2^27 < 0.38 * 2^31 (always fits in int32_t and
  //     keeps d_magic in [2^52, 2^53)).
  //   - residual + s_lo + a_lo^2 + b_lo^2 error: < 2^-35.0 ULP
  //   - r_inv_78 relative error:                 < 2^-36.4 ULP
  //   - quadratic remainder R^2 / (8 * r_hi^3):  < 2^-36.8 ULP
  //   - magic FMA rounding + >> exp_inc:         < 1.0 Q16.16 unit
  // Total: |delta_exact * 2^16 - delta_fixed| < 1.01 Q16.16 units.
  double rem_hi = fputil::multiply_add(-r_hi, r_hi, s_hi);
  double rem = rem_hi + s_lo;
  double r_inv_78 = r_hi * s_inv;
  double d_magic = fputil::multiply_add(rem, r_inv_78, 0x1.8p52);

  uint64_t r_bits = cpp::bit_cast<uint64_t>(r_hi);
  unsigned exp_inc = static_cast<unsigned>((r_bits >> 52) - 1023ULL);
  uint16_t out_exp =
      static_cast<uint16_t>(a_exp + static_cast<uint16_t>(exp_inc));
  uint64_t y1 = (r_bits << 11) | (1ULL << 63);

  int32_t delta_raw = static_cast<int32_t>(cpp::bit_cast<uint64_t>(d_magic));
  int32_t delta_fixed = delta_raw >> exp_inc;

  // Ziv's rounding test on the 15 fractional bits below round_bit (bit 15).
  // Rejecting [-4, +3] around any multiple of 2^15 covers |err| < 1.01 with
  // ~3x margin and passes with probability > 1 - 2^-12.
  uint32_t frac15 = (static_cast<uint32_t>(delta_fixed) + 4U) & 0x7FFFU;
  if (LIBC_UNLIKELY(frac15 < 8U))
    return hypotf80_double_internal::hypotf80_exact_ordered(a_exp, a_sig, b_exp,
                                                            b_sig);

  int64_t delta_int = static_cast<int64_t>(delta_fixed >> 16);
  uint64_t y_root = y1 + static_cast<uint64_t>(delta_int);
  // Reject wraps below 2^63 or above 2^64 (bit 63 becomes 0 in both cases)
  // before checking overflow, since r_hi can round up to 2.0 (out_exp ==
  // 0x7FFF) while sqrt(a^2 + b^2) < 2^16384 (delta_int < 0).
  if (LIBC_UNLIKELY(static_cast<int64_t>(y_root) >= 0))
    return hypotf80_double_internal::hypotf80_exact_ordered(a_exp, a_sig, b_exp,
                                                            b_sig);

  if (LIBC_UNLIKELY(out_exp >= 0x7FFFU))
    return fputil::set_overflow<Float80, double>();

  uint32_t round_bit_u = (static_cast<uint32_t>(delta_fixed) >> 15) & 1U;
  uint32_t inc = incs.inc0 | (round_bit_u & incs.inc1);
  uint64_t new_sig = y_root + inc;
  if (LIBC_UNLIKELY(new_sig == 0)) {
    ++out_exp;
    new_sig = 1ULL << 63;
    if (LIBC_UNLIKELY(out_exp >= 0x7FFFU))
      return fputil::set_overflow<Float80, double>();
  }
  return hypotf80_internal::make_f80(out_exp, new_sig);
#else
  // Compute double sqrt(s_d) and 1.0 / s_d in parallel from the top 53 bits
  // of a_sig and b_sig while computing the 128-bit upper sum of squares below:
  //   da = trunc53(a_sig * 2^-63) in [1, 2)
  //   db = trunc53(b_sig * 2^(-63 - exp_diff)) in [2^-32, 2)
  double da = cpp::bit_cast<double>((a_sig >> 11) + (1022ULL << 52));
  double db =
      cpp::bit_cast<double>((b_sig >> 11) + ((1022ULL << 52) - exp_shift));
  double p_hi = da * da;
  double q_hi = db * db;
  double s_d = p_hi + q_hi;
  double r_d = fputil::sqrt<double>(s_d);
  double s_inv = 1.0 / s_d;
  double r_inv = r_d * s_inv;

  // Compute exact 128-bit upper-word sum sum_hi in [2^126, 2^128) where:
  //   a^2 + b^2 = (sum_hi + sum_lo * 2^-128) * 2^(2 * (out_exp - 16383 - 63)).
  UInt128 a_sq = static_cast<UInt128>(a_sig) * static_cast<UInt128>(a_sig);
  UInt128 b_sq = static_cast<UInt128>(b_sig) * static_cast<UInt128>(b_sig);
  unsigned shift = exp_diff << 1;
  UInt128 b_hi = b_sq >> shift;
  UInt128 raw_sum = a_sq + b_hi;
  uint64_t carry_u = (raw_sum < a_sq) ? 1ULL : 0ULL;
  uint16_t out_exp =
      static_cast<uint16_t>(a_exp + static_cast<uint16_t>(carry_u));
  UInt128 sum_hi = carry_u ? ((UInt128(1) << 126) | (raw_sum >> 2)) : raw_sum;

  // da in [1, 2) and db in [2^-32, 2) imply s = da^2 + db^2 in (1, 8), where
  // da^2 + db^2 = 4 has no dyadic solution and sqrt(2) is irrational, so
  // earlier FP ops already raise FE_INEXACT in RN-only mode.
  fputil::RoundingIncrements incs =
      fputil::rounding_increments<double, /*RaiseInexact=*/false>();

  // Extract 53-bit seed y1 = r_d * 2^(63 - carry) and Q2.62 reciprocal sqrt
  // r62 = r_inv * 2^(62 + carry) (valid when rd_exp == 0 and ri_exp == 1022).
  uint64_t rd_bits = cpp::bit_cast<uint64_t>(r_d);
  int rd_exp =
      static_cast<int>(rd_bits >> 52) - 1023 - static_cast<int>(carry_u);
  uint64_t y1 = (rd_bits << 11) | (1ULL << 63);

  uint64_t ri_bits = cpp::bit_cast<uint64_t>(r_inv);
  int ri_exp = static_cast<int>(ri_bits >> 52) + static_cast<int>(carry_u);
  int64_t r62 = static_cast<int64_t>(((ri_bits << 12) >> 3) | (1ULL << 61));

  // Single 96-bit fixed-point Newton step (Q32.32 delta_fixed):
  //   d1 = sum_hi - y1^2  (|d1| < 19 * 2^74 < 2^79, all four rounding modes)
  //   d1_top = int64_t(d1 >> 30)  (|d1_top| < 2^49)
  //   delta_fixed = floor((d1_top * r62) / 2^64)
  // Error analysis for all four IEEE 754 rounding modes:
  //   - quadratic remainder:  [-2^-5, 0]
  //   - r62 relative error:   [-2^-4, +2^-4]
  //   - d1 >> 30 truncation:  [0, +2^-2]
  //   - floor >> 64:          [0, +1)
  //   - sum_lo * 2^-128 tail: [0, +2^-32)
  // Hence:
  //   -1 < 2^32 * (sqrt(sum_hi + sum_lo * 2^-128) - y1) - delta_fixed < +2.
  UInt128 y1_sq = static_cast<UInt128>(y1) * static_cast<UInt128>(y1);
  Int128 d1 = static_cast<Int128>(sum_hi - y1_sq);
  int64_t d1_top = static_cast<int64_t>(d1 >> 30);
  int64_t delta_fixed = static_cast<int64_t>(
      (static_cast<Int128>(d1_top) * static_cast<Int128>(r62)) >> 64);

  // Ziv's rounding test on the 31 fractional bits below round_bit (bit 31).
  // Rejecting [-16, +15] around any multiple of 2^31 covers (-1, +2) (including
  // 2^63 and 2^64 boundaries) and passes with probability > 1 - 2^-26.
  uint32_t frac31 = (static_cast<uint32_t>(delta_fixed) + 16U) & 0x7FFF'FFFFU;
  if (LIBC_UNLIKELY(frac31 < 32U || (rd_exp | (ri_exp - 1022)) != 0))
    return hypotf80_double_internal::hypotf80_exact_ordered(a_exp, a_sig, b_exp,
                                                            b_sig);

  if (LIBC_UNLIKELY(out_exp >= 0x7FFFU))
    return fputil::set_overflow<Float80, double>();

  int64_t delta_int = delta_fixed >> 32;
  uint64_t y_root = y1 + static_cast<uint64_t>(delta_int);
  uint32_t round_bit_u = static_cast<uint32_t>(delta_fixed) >> 31;
  uint32_t inc = incs.inc0 | (round_bit_u & incs.inc1);
  uint64_t new_sig = y_root + inc;
  if (LIBC_UNLIKELY(new_sig == 0)) {
    ++out_exp;
    new_sig = 1ULL << 63;
    if (LIBC_UNLIKELY(out_exp >= 0x7FFFU))
      return fputil::set_overflow<Float80, double>();
  }
  return hypotf80_internal::make_f80(out_exp, new_sig);
#endif // LIBC_TARGET_CPU_HAS_FMA_DOUBLE
}

} // namespace double_eval
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF80_DOUBLE_EVAL_H
