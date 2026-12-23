//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Hardware double-precision implementation of hypot.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_HYPOT_DOUBLE_EVAL_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_HYPOT_DOUBLE_EVAL_H

#include "hdr/errno_macros.h"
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
#include "src/__support/uint128.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace double_eval {

#ifndef LIBC_MATH_HAS_SKIP_ACCURATE_PASS

namespace internal {

// Round a truncated double significand with exact round and sticky bits in
// hardware double arithmetic without querying the rounding mode.
//
// Inputs:
//   out_exp in [0, MAX_BIASED_EXPONENT - 1]
//   y_mant  in [0, 2^FRAC - 1] (52-bit trailing fraction)
//   round_bit, sticky encode the exact fractional remainder in units of ulp:
//     (0, 0) -> exact value (tail = 0)
//     (0, 1) -> strictly in (0, 0.5) * ulp  (represented by tail = 0.25 * ulp)
//     (1, 0) -> exact midpoint 0.5 * ulp    (represented by tail = 0.50 * ulp)
//     (1, 1) -> strictly in (0.5, 1) * ulp  (represented by tail = 0.75 * ulp)
//
// In all four cases, base + tail rounds identically to the exact value for all
// four IEEE 754 rounding modes, handles mantissa carry into out_exp + 1, sets
// FE_INEXACT iff (round_bit || sticky), and raises FE_OVERFLOW on overflow.
LIBC_INLINE double finish_round_double(uint64_t out_exp, uint64_t y_mant,
                                       bool round_bit, bool sticky) {
  using FPBits = fputil::FPBits<double>;
  constexpr int FRAC = FPBits::FRACTION_LEN;
  constexpr uint64_t HALF_MANT = uint64_t(1) << (FRAC - 1);

  bool inexact = round_bit || sticky;
  // 0.25 and 0.50 have zero fraction; 0.75 = 1.5 * 2^-1 has fraction HALF_MANT.
  uint64_t tail_mant = (round_bit && sticky) ? HALF_MANT : 0;

  if (LIBC_LIKELY(out_exp >= static_cast<uint64_t>(FRAC + 3))) {
    // Since out_exp >= FRAC + 3, tail_exp >= 1 even when round_bit == 0, so
    //   tail = (0.5 * round_bit + 0.25 * sticky) * ulp(base)
    // is a normal double.
    uint64_t tail_exp =
        (out_exp - (FRAC + 2)) + static_cast<uint64_t>(round_bit);
    uint64_t tail_bits = inexact ? ((tail_exp << FRAC) | tail_mant) : 0;
    double base = cpp::bit_cast<double>((out_exp << FRAC) | y_mant);
    double tail = cpp::bit_cast<double>(tail_bits);
    LIBC_DO_NOT_OPTIMIZE_ROUNDING(tail);
    double res = base + tail;
    if (LIBC_UNLIKELY(out_exp == FPBits::MAX_BIASED_EXPONENT - 1 &&
                      FPBits(res).is_inf()))
      fputil::set_errno_if_required(ERANGE);
    return res;
  }

  // Small normal (1 <= out_exp <= FRAC + 2) or subnormal (out_exp == 0):
  // directly forming tail = 0.25 * ulp(base) would underflow into subnormals.
  // Instead, round at unit-ULP scale:
  //   base = 2^FRAC + y_mant   (ulp(base) = 1)
  //   tail = 0.5 * round_bit + 0.25 * sticky
  // Subtracting UNIT_ULP_EXP = (EXP_BIAS + FRAC) << FRAC leaves either y_mant,
  // y_mant + 1, or (1 << FRAC) on carry out of bit FRAC - 1, so adding
  // (out_exp << FRAC) restores the exact biased exponent (including 0 -> 1).
  constexpr uint64_t UNIT_ULP_EXP =
      static_cast<uint64_t>(FPBits::EXP_BIAS + FRAC) << FRAC;
  uint64_t tail_exp = static_cast<uint64_t>(FPBits::EXP_BIAS - 2) +
                      static_cast<uint64_t>(round_bit);
  uint64_t tail_bits = inexact ? ((tail_exp << FRAC) | tail_mant) : 0;
  double base = cpp::bit_cast<double>(UNIT_ULP_EXP | y_mant);
  double tail = cpp::bit_cast<double>(tail_bits);
  LIBC_DO_NOT_OPTIMIZE_ROUNDING(tail);
  double rounded = base + tail;
  uint64_t res_bits =
      (cpp::bit_cast<uint64_t>(rounded) - UNIT_ULP_EXP) + (out_exp << FRAC);
  return cpp::bit_cast<double>(res_bits);
}

// Exact 128-bit integer-aligned accurate path initialized by hardware double
// sqrt.
//
// Assumes finite ordered magnitudes a_abs >= b_abs > 0 with
//   (a_abs >> 52) - (b_abs >> 52) <= 54.
//
// Algorithm:
//   1. Represent |a| and |b| as scaled 54-bit even integers (shifted left by 1
//      to include the half-ULP rounding bit, with implicit leading bit
//      ONE = 2^53 for normal inputs):
//        a^2 + b^2 = (a_mant^2 + b_mant^2 * 2^(-shift_length)) * 2^(2*(e_a-53))
//      where shift_length = 2 * (a_exp - b_exp) in [0, 108].
//   2. Split the scaled sum of squares into its integer part and fractional
//      tail:
//        a_mant^2 + b_mant^2 * 2^(-shift_length) = sum + theta,  theta in [0,1)
//      where sum fits in UInt128 (sum < 2^109) and sticky_bits = (theta > 0).
//      Because sum is an integer and theta in [0, 1),
//        floor(sqrt(sum + theta)) = floor(sqrt(sum)),
//      and sqrt(sum + theta) is exact iff (sum - y_new^2 == 0 && !sticky_bits).
//   3. Overlap a hardware double sqrt approximation r_approx with the UInt128
//      squaring, then refine y_new = floor(sqrt(sum)) via an exact signed
//      64-bit residual rem = sum - y_new^2.
//   4. Round via finish_round_double without querying the rounding mode.
LIBC_NOINLINE LIBC_COLD LIBC_INLINE double hypot_accurate(uint64_t a_abs,
                                                          uint64_t b_abs) {
  using FPBits = fputil::FPBits<double>;
  constexpr int FRAC = FPBits::FRACTION_LEN;
  constexpr uint64_t ONE = uint64_t(1) << (FRAC + 1);

  uint64_t a_exp = a_abs >> FRAC;
  uint64_t b_exp = b_abs >> FRAC;
  uint64_t out_exp = a_exp;

  // Shift significands left by 1 bit to include the half-ULP rounding bit.
  uint64_t a_mant = (a_abs & FPBits::FRACTION_MASK) << 1;
  uint64_t b_mant = (b_abs & FPBits::FRACTION_MASK) << 1;

  double r_approx = 0.0;

  // Compute hardware sqrt estimate
  //   r_approx ~ sqrt(a_mant^2 + b_mant^2 * 2^(-2 * (a_exp - b_exp)))
  // early so it overlaps the 128-bit sum-of-squares below.
  constexpr uint64_t TARGET_EXP =
      static_cast<uint64_t>(FPBits::EXP_BIAS + FRAC + 1) << FRAC;
  if (LIBC_LIKELY(b_exp != 0)) {
    // Both inputs are normal with a_exp - b_exp <= 54. Shifting both exponents
    // by off places da = a_mant in [2^53, 2^54) and
    //   db_s = b_mant * 2^(-(a_exp - b_exp)) in [2^-1, 2^54)
    // exactly, so da^2 + db_s^2 in [2^106, 2^109) cannot overflow or underflow.
    uint64_t off = TARGET_EXP - (a_abs & FPBits::EXP_MASK);
    double da = cpp::bit_cast<double>(a_abs + off);
    double db_s = cpp::bit_cast<double>(b_abs + off);
    double db_sq = db_s * db_s;
    double s_approx = fputil::multiply_add(da, da, db_sq);
    r_approx = fputil::sqrt<double>(s_approx);
    a_mant |= ONE;
    b_mant |= ONE;
  } else {
    // TARGET_EXP | frac == 2^53 + 2 * frac == 2^53 + mant.
    // For normal a (a_exp != 0), a_mant = 2^53 + 2 * frac = TARGET_EXP | frac.
    // For subnormal inputs (exp == 0), subtracting 2^53 is exact by Sterbenz's
    // Lemma for all four rounding modes, avoiding 64-bit integer-to-double
    // conversion libcalls on 32-bit targets.
    constexpr double TWO_53 = 0x1.0p+53;
    double da =
        cpp::bit_cast<double>(TARGET_EXP | (a_abs & FPBits::FRACTION_MASK));
    if (a_exp != 0) {
      a_mant |= ONE;
    } else {
      da -= TWO_53;
      a_exp = 1;
    }
    b_exp = 1;
    double db_biased =
        cpp::bit_cast<double>(TARGET_EXP | (b_abs & FPBits::FRACTION_MASK));
    double db = db_biased - TWO_53;
    double b_scale = cpp::bit_cast<double>(
        static_cast<uint64_t>(FPBits::EXP_BIAS - (a_exp - b_exp)) << FRAC);
    double db_s = db * b_scale;
    double db_sq = db_s * db_s;
    double s_approx = fputil::multiply_add(da, da, db_sq);
    r_approx = fputil::sqrt<double>(s_approx);
  }

  UInt128 a_mant_sq = static_cast<UInt128>(a_mant) * a_mant;
  UInt128 b_mant_sq = static_cast<UInt128>(b_mant) * b_mant;

  // Align b_mant^2 to a_mant^2 by shifting right by 2 * (a_exp - b_exp),
  // recording any shifted-out non-zero bits in sticky_bits.
  unsigned shift_length = static_cast<unsigned>(2 * (a_exp - b_exp));
  UInt128 b_shifted = b_mant_sq >> shift_length;
  bool sticky_bits = (b_shifted << shift_length) != b_mant_sq;

  UInt128 sum = a_mant_sq + b_shifted;
  bool normal_carry = false;
  if (LIBC_LIKELY(out_exp != 0)) {
    // For normal |a|, sum in [2^106, 2^109). If sum >= (2 * ONE)^2 = 2^108,
    // sqrt(sum) >= 2 * ONE enters the next binade: shift sum right by 2 bits
    // (halving sqrt(sum) back into [ONE, 2 * ONE)), fold the 2 shifted-out bits
    // into sticky_bits, and increment out_exp.
    constexpr UInt128 NORMAL_CARRY_BOUND = UInt128(1) << (2 * (FRAC + 1) + 2);
    normal_carry = sum >= NORMAL_CARRY_BOUND;
    sticky_bits = sticky_bits ||
                  (normal_carry && ((static_cast<uint64_t>(sum) & 3ULL) != 0));
    sum = normal_carry ? (sum >> 2) : sum;
    out_exp += normal_carry ? 1ULL : 0ULL;
    if (LIBC_UNLIKELY(out_exp >= FPBits::MAX_BIASED_EXPONENT)) {
      // Exact hypot >= 2^1024, which overflows for all four rounding modes.
      return fputil::set_overflow<double>();
    }
  }

  // Refine the hardware sqrt estimate to the exact integer square root
  //   y_new = floor(sqrt(sum)),  rem = sum - y_new^2 in [0, 2 * y_new].
  //
  // Error bound for all four rounding modes (FMA and non-FMA):
  //   - s_approx has relative error < (2 + 2^-52) * 2^-52, so r_approx has
  //     relative error < (2 + 2^-50) * 2^-52 against
  //     sqrt(a_mant^2 + b_mant^2 * 2^-shift).
  //   - After shifting right by normal_carry, sqrt(sum) < 2^54, so including
  //     the truncated tail theta in [0, 1) and integer truncation:
  //       |y_new - sqrt(sum)| < (2 + 2^-50) * 2^-52 * 2^54 + 5/4 < 10.
  //   - Therefore:
  //       |sum - y_new^2| = |y_new - sqrt(sum)| * (y_new + sqrt(sum))
  //                       < 10 * (2 * 2^54 + 10) < 2^59 < 2^63,
  //     so signed int64_t rem and the step updates (2 * y_new +/- 1 < 2^55)
  //     are exact without overflow.
  // Extract floor(r_approx) >> normal_carry directly from IEEE 754 bits to
  // avoid 64-bit double-to-integer conversion libcalls on 32-bit targets.
  // Since r_approx in (2, 2^55), r_shift = e - 52 - normal_carry in [-51, 2].
  uint64_t r_bits = cpp::bit_cast<uint64_t>(r_approx);
  uint64_t r_sig = (r_bits & FPBits::FRACTION_MASK) | (uint64_t(1) << FRAC);
  int r_shift = static_cast<int>(r_bits >> FRAC) - (FPBits::EXP_BIAS + FRAC) -
                static_cast<int>(normal_carry);
  uint64_t y_new = (r_shift >= 0) ? (r_sig << r_shift) : (r_sig >> (-r_shift));
  int64_t rem = static_cast<int64_t>(sum - static_cast<UInt128>(y_new) * y_new);
  // (y_new - 1)^2 = y_new^2 - (2 * y_new - 1)
  while (rem < 0) {
    rem += static_cast<int64_t>(2 * y_new - 1);
    --y_new;
  }
  // (y_new + 1)^2 = y_new^2 + (2 * y_new + 1)
  while (rem >= static_cast<int64_t>(2 * y_new + 1)) {
    rem -= static_cast<int64_t>(2 * y_new + 1);
    ++y_new;
  }

  // Bit 0 of y_new is the half-ULP rounding bit. Strip the implicit leading
  // bit ONE = 2^53; if both inputs were subnormal (out_exp == 0) and
  // y_new >= ONE, the exact result is >= min_normal, so promote out_exp to 1.
  bool round_bit = (y_new & 1ULL) != 0;
  if (y_new >= ONE) {
    y_new -= ONE;
    if (out_exp == 0)
      out_exp = 1;
  }

  bool rem_nonzero = sticky_bits || (rem != 0);
#ifndef LIBC_MATH_HAS_NO_EXCEPT
  if (LIBC_UNLIKELY(out_exp == 0 && (round_bit || rem_nonzero))) {
    bool underflow = true;
    // IEEE 754 after-rounding tininess at min_normal:
    // When out_exp == 0, both inputs are subnormal and
    //   hypot(a, b) = sqrt(sum) * 2^-1075 < ONE * 2^-1075 = 2^-1022,
    // where 1 unit of y_new equals 1 ULP (2^-1075) of the unbounded-exponent
    // binade [2^-1023, 2^-1022).
    // - If y_new <= ONE - 2, then hypot(a, b) < (ONE - 1) * 2^-1075, so
    //   53-bit unbounded rounding stays < min_normal in all rounding modes.
    // - If y_new == ONE - 1, then sum = 4(A^2 + B^2) = 0 (mod 4) while
    //   (ONE - 1)^2 = 1 (mod 4), so rem >= 3 and sqrt(sum) lies strictly in
    //   (ONE - 1, ONE), crossing the midpoint ONE - 1/2 iff
    //     sum > (ONE - 1)^2 + (ONE - 1) + 1/4  <=>  rem >= ONE.
    //   Adding 0.75 (rem >= ONE) or 0.25 (rem < ONE) to 2^53 - 1 carries to
    //   2^53 in the exact rounding modes where unbounded rounding reaches
    //   min_normal (RN/RU for rem >= ONE; RU only for rem < ONE).
    if constexpr (fputil::UNDERFLOW_AFTER_ROUNDING) {
      if (y_new == ONE - 1) {
#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
        underflow = (rem < static_cast<int64_t>(ONE));
#else
        constexpr double MAX_UNB = 0x1.fffffffffffffp+52;
        double tail_unb = (rem >= static_cast<int64_t>(ONE)) ? 0.75 : 0.25;
        LIBC_DO_NOT_OPTIMIZE_ROUNDING(tail_unb);
        underflow = (MAX_UNB + tail_unb) < 0x1.0p+53;
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
      }
    }
    if (underflow)
      fputil::raise_underflow_except_if_required<double>();
  }
#endif // !LIBC_MATH_HAS_NO_EXCEPT

  return finish_round_double(out_exp, y_new >> 1, round_bit, rem_nonzero);
}

} // namespace internal

#endif // !LIBC_MATH_HAS_SKIP_ACCURATE_PASS

LIBC_ALWAYS_INLINE double hypot(double x, double y) {
  using FPBits = fputil::FPBits<double>;
  using fputil::DoubleDouble;

  uint64_t x_abs = FPBits(x).uintval() & FPBits::EXP_SIG_MASK;
  uint64_t y_abs = FPBits(y).uintval() & FPBits::EXP_SIG_MASK;

  // Order raw magnitudes branchlessly in integer registers for range/gap checks
  // and exact fallback, avoiding a 50/50 data-dependent branch on FP registers.
  uint64_t a_abs = (x_abs >= y_abs) ? x_abs : y_abs;
  uint64_t b_abs = (x_abs >= y_abs) ? y_abs : x_abs;

  double xs = x;
  double ys = y;
  double scale_back = 1.0;
  bool is_scaled = false;

  constexpr uint64_t EXP_GAP_LIMIT = 54ULL << FPBits::FRACTION_LEN;
  constexpr uint64_t LARGE_EXP_BOUND = (500ULL + FPBits::EXP_BIAS)
                                       << FPBits::FRACTION_LEN;
  constexpr uint64_t SMALL_EXP_BOUND = (FPBits::EXP_BIAS - 400ULL)
                                       << FPBits::FRACTION_LEN;

  if (LIBC_UNLIKELY(a_abs >= LARGE_EXP_BOUND)) {
    // The larger magnitude is >= 2^500 (or Inf/NaN).
    if (a_abs >= FPBits::EXP_MASK) {
      FPBits x_bits(x);
      FPBits y_bits(y);
      if (x_bits.is_signaling_nan() || y_bits.is_signaling_nan()) {
        fputil::raise_except_if_required(FE_INVALID);
        return FPBits::quiet_nan().get_val();
      }
      if (x_bits.is_inf() || y_bits.is_inf())
        return FPBits::inf().get_val();
      if (x_bits.is_nan())
        return x;
      return y;
    }

    // Check the exponent gap before scaling down so pre-scaling does not
    // generate spurious underflow exceptions.
    if (LIBC_UNLIKELY(a_abs - b_abs >= EXP_GAP_LIMIT)) {
      double res = FPBits(a_abs).get_val() + FPBits(b_abs).get_val();
      if (LIBC_UNLIKELY(FPBits(res).is_inf()))
        fputil::set_errno_if_required(ERANGE);
      return res;
    }

    // Any scaling factor < 2^(-1024/2) = 2^-512 prevents overflow when
    // squaring.
    xs *= 0x1.0p-600;
    ys *= 0x1.0p-600;
    scale_back = 0x1.0p600;
    is_scaled = true;
  } else if (LIBC_UNLIKELY(b_abs < SMALL_EXP_BOUND)) {
    // The smaller magnitude is < 2^-400 (or 0). Check zero and exponent gap
    // before scaling up so a * 2^600 cannot overflow when e_a >= 424.
    if (LIBC_UNLIKELY(b_abs == 0 || (a_abs - b_abs >= EXP_GAP_LIMIT)))
      return FPBits(a_abs).get_val() + FPBits(b_abs).get_val();

    if (LIBC_UNLIKELY(a_abs < (1ULL << FPBits::FRACTION_LEN))) {
      // Both inputs are non-zero subnormals; delegate directly to the exact
      // integer path to avoid double rounding and subnormal microcode assists.
#ifndef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
      return internal::hypot_accurate(a_abs, b_abs);
#endif // !LIBC_MATH_HAS_SKIP_ACCURATE_PASS
    }

    // Any scaling factor > 2^((1074 + 52)/2) = 2^563 prevents underflow when
    // squaring.
    xs *= 0x1.0p600;
    ys *= 0x1.0p600;
    scale_back = 0x1.0p-600;
    is_scaled = true;
  } else if (LIBC_UNLIKELY(a_abs - b_abs >= EXP_GAP_LIMIT)) {
    // When the gap in the exponent of `a` and `b` satisfies
    //   a_abs - b_abs >= 54 * 2^52,
    // we have
    //   |b| < ufp(a) * 2^(-53) = ulp(a) / 2.
    // So for b != 0:
    //   |a| < hypot(x, y) = sqrt(a^2 + b^2)
    //       < sqrt((|a| + |b|)^2)
    //       = |a| + |b|
    //       < |a| + ulp(a) / 2.
    // Hence, we can return
    //   |a| + |b|
    // to perform correct rounding for all four rounding modes.
    return FPBits(a_abs).get_val() + FPBits(b_abs).get_val();
  }

  // sum.hi + sum.lo ~ xs^2 + ys^2.
  // Order the squared leading terms branchlessly in FP registers (strict '>'
  // lowers to vmaxsd/vminsd on x86-64 and fcsel on AArch64) so FastTwoSum
  // receives a_sq_hi >= b_sq_hi for all four rounding modes.
  DoubleDouble x_sq = fputil::exact_mult(xs, xs);
  DoubleDouble y_sq = fputil::exact_mult(ys, ys);
  double a_sq_hi = (x_sq.hi > y_sq.hi) ? x_sq.hi : y_sq.hi;
  double b_sq_hi = (x_sq.hi > y_sq.hi) ? y_sq.hi : x_sq.hi;
  DoubleDouble sum = fputil::exact_add(a_sq_hi, b_sq_hi);
  double sum_lo_tail = x_sq.lo + y_sq.lo;
  sum.lo += sum_lo_tail;

  // Let hi = sum.hi and lo = sum.lo.
  // To compute r_hi + r_lo ~ sqrt(hi + lo):
  // - First we use fast sqrt instruction to get:
  //     r_hi ~ sqrt(hi)
  // - Then use Taylor expansion:
  //     f(hi + lo) = f(hi) + f'(hi) * lo + f''(hi) * lo^2 / 2 + ...
  //   with f(x) = sqrt(x):
  //     sqrt(hi + lo) ~ sqrt(hi) + lo / (2 * sqrt(hi)).
  // - Subtract r_hi to find the correction term:
  //     sqrt(hi + lo) - r_hi ~ (sqrt(hi) - r_hi) + lo / (2 * sqrt(hi)).
  // - Instead of finding the rounding error sqrt(hi) - r_hi directly, we use
  //   the squared residual d = hi - r_hi^2, which can be calculated accurately
  //   in double-double.  Then, using the same Taylor approximation of sqrt(x)
  //   as above:
  //     sqrt(hi) - r_hi = sqrt(r_hi^2 + d) - r_hi
  //                     ~ sqrt(r_hi^2) + d / (2 * sqrt(r_hi^2)) - r_hi
  //                     = d / (2 * r_hi).
  // - Similarly,
  //     1 / sqrt(hi) = 1 / sqrt(r_hi^2 + d)
  //                  ~ 1 / sqrt(r_hi^2) - d / (2 * (r_hi^2)^(3/2))
  //                  = 1 / r_hi - d / (2 * r_hi^3).
  // - Putting them together, we have the correction term:
  //     sqrt(hi + lo) - r_hi
  //       ~ (lo + d) / (2 * r_hi) - lo * d / (4 * r_hi^3)
  //       ~ (hi + lo - r_hi^2) / (2 * r_hi).
  // - When computing hi + lo - r_hi^2, we pair (hi - r_sq.hi) and
  //   (lo - r_sq.lo), since `r_sq.hi` is very close to `hi`, and the
  //   subtraction is exact by Sterbenz's Lemma.
  // - Taking intermediate roundings and Ziv-test rounding error for all four
  //   rounding modes into consideration, the total relative error is bounded by
  //   13.5 * 2^-104 (FMA) and 15 * 2^-104 (non-FMA), strictly below
  //   2^-100 = 16 * 2^-104.

  // |sqrt(sum.hi) - r_hi| < ulp(r_hi) <= 2^-52 * r_hi.
  double r_hi = fputil::sqrt<double>(sum.hi);
  // r_inv ~ 1 / (2 * r_hi)
  double r_inv = 0.5 / r_hi;
  // r_hi^2
  DoubleDouble r_sq = fputil::exact_mult(r_hi, r_hi);
  // (hi + lo - r_hi^2)
  double diff_lo = sum.lo - r_sq.lo;
  double diff_hi = r_sq.hi - sum.hi;
  double num_lo = diff_lo - diff_hi;
  // (hi + lo - r_hi^2) / (2 * r_hi)
  double r_lo = num_lo * r_inv;

#ifdef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
  // TODO: What's the worst error if we just do:
  //   return sqrt(a*a + b*b) * scale_back;
  // without all the double-double computations?
  double r_sum = r_hi + r_lo;
  if (LIBC_LIKELY(!is_scaled))
    return r_sum;
  if (LIBC_UNLIKELY(r_sum >= 0x1.0p+424))
    return fputil::set_overflow<double>();
  return r_sum * scale_back;
#else
  constexpr double ERR = 0x1.0p-100;

  // Ziv's rounding test.
  double lo_up = fputil::multiply_add(r_hi, ERR, r_lo);
  double lo_dn = fputil::sub_multiply(r_lo, r_hi, ERR);
  double upper = r_hi + lo_up;
  double lower = r_hi + lo_dn;

  if (LIBC_LIKELY(upper == lower)) {
    if (LIBC_LIKELY(!is_scaled))
      return upper;
    // When scaled down by 2^-600 (scale_back = 2^600), upper * 2^600 overflows
    // in the active rounding mode iff upper >= 2^424 (scaled-up values satisfy
    // upper < 2^255 << 2^424).
    if (LIBC_UNLIKELY(upper >= 0x1.0p+424))
      return fputil::set_overflow<double>();
    return upper * scale_back;
  }

  return internal::hypot_accurate(a_abs, b_abs);
#endif // LIBC_MATH_HAS_SKIP_ACCURATE_PASS
}

} // namespace double_eval
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_HYPOT_DOUBLE_EVAL_H
