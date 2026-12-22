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
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/double_double.h"
#include "src/__support/FPUtil/except_value_utils.h"
#include "src/__support/FPUtil/hypot.h"
#include "src/__support/FPUtil/multiply_add.h"
#include "src/__support/FPUtil/sqrt.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace double_eval {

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
      return fputil::hypot(x, y);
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

  return fputil::hypot(x, y);
#endif // LIBC_MATH_HAS_SKIP_ACCURATE_PASS
}

} // namespace double_eval
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_HYPOT_DOUBLE_EVAL_H
