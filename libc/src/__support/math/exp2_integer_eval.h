//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Integer-only implementation of exp2(x).
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_EXP2_INTEGER_EVAL_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_EXP2_INTEGER_EVAL_H

#include "hdr/fenv_macros.h"
#include "src/__support/CPP/bit.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/frac128.h"
#include "src/__support/frac64.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/exp2_integer_utils.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace static_rounding {

/**
 * Evaluates 2^x from a normalized, unsigned fixed-point magnitude.
 *
 * Magnitude is x_s_shifted_frac * 2^(x_e_unbiased - 127).
 *
 * The callers must handle the specials before calling this function, example:
 * - Zeros
 * - +-inf
 * - sNaN/qNaN
 * - Positive overflow (x >= 1024)
 * - Negative inputs at or below the underflow cutoff (x <= -1075)
 * - Tiny inputs (|x| < 2^-54), which require rounding near 1
 *
 * Correctness of final rounding depends on the caller's scaling.
 *
 * @param is_neg The sign of x
 * @param x_e_unbiased Binary exponent of the normalized magnitude.
 * @param x_s_shifted_frac The shifted significand part, casted into fixed-point
 * `Frac128`
 * @param rounding  FE_* rounding mode
 *
 * @return binary64 encoding of the rounded result.
 */
LIBC_ALWAYS_INLINE uint64_t exp2_eval_bits(bool is_neg, int x_e_unbiased,
                                           Frac128 x_s_shifted_frac,
                                           int rounding) {
  using FPBits = fputil::FPBits<double>;

  uint64_t integral_abs = 0;
  Frac128 input_frac;
  if (x_e_unbiased >= 0) {
    uint32_t shift = static_cast<uint32_t>(63 - x_e_unbiased);
    integral_abs = (x_s_shifted_frac >> (64 + shift)).val[0];
    input_frac = x_s_shifted_frac << (x_e_unbiased + 1);
  } else {
    input_frac = x_s_shifted_frac >> static_cast<uint32_t>(-x_e_unbiased - 1);
  }

  if (is_neg && (input_frac.val[0] || input_frac.val[1])) {
    ++integral_abs;
    input_frac = ~input_frac + Frac128(1);
  }

  constexpr uint64_t SHIFTED_EXP_BIAS = uint64_t(FPBits::EXP_BIAS) << 20;
  uint64_t shifted_integral_abs = integral_abs << 20;
  uint64_t x_e_biased_bits = is_neg ? SHIFTED_EXP_BIAS - shifted_integral_abs
                                    : SHIFTED_EXP_BIAS + shifted_integral_abs;

  int exp_below_min = static_cast<int>(integral_abs) - FPBits::EXP_BIAS;
  Frac64 fast_path_result = exp2_fast_path(input_frac.val[1]);

#ifdef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
  return exp2_handle_rounding(fast_path_result, is_neg, exp_below_min,
                              x_e_biased_bits, rounding);
#endif // LIBC_MATH_HAS_SKIP_ACCURATE_PASS

  // Ziv's rounding test
  uint32_t shift = is_neg && exp_below_min >= 0
                       ? static_cast<uint32_t>(12 + exp_below_min)
                       : 11;
  uint64_t mask = UINT64_MAX >> (64 - shift);
  uint64_t tail = fast_path_result.val[0];

  if (rounding == FE_TONEAREST)
    tail += uint64_t(1) << (shift - 1);

  constexpr uint64_t ROUNDING_ERROR = 32;
  bool is_hard = ((tail + ROUNDING_ERROR) & mask) <= 2 * ROUNDING_ERROR;

  if (LIBC_LIKELY(!is_hard))
    return exp2_handle_rounding(fast_path_result, is_neg, exp_below_min,
                                x_e_biased_bits, rounding);

  return exp2_accurate_path(input_frac, is_neg, exp_below_min, x_e_biased_bits,
                            rounding);
}

// Statically rounded, no-except implementation of exp2 using integer-only
// arithmetic.
LIBC_ALWAYS_INLINE double exp2(double x, int rounding) {
  using FPBits = fputil::FPBits<double>;

  // Bound constants
  // TODO: validate, getting 1-ULP max errors. The bug now sits inside either
  // the bound checking, or the correct rounding handling code.
  constexpr uint64_t SMALL_EXP_BOUND = 969;  // exponent of 2^-54
  constexpr uint64_t LARGE_EXP_BOUND = 1033; // exponent of 1024
  constexpr uint64_t UNDERFLOW_BOUND = 0x4090'cc00'0000'0000; // 1075

  // Other constants
  constexpr uint64_t ABS_MASK = 0x7fff'ffff'ffff'ffff;
  constexpr uint64_t ONE_B64 = FPBits::one().uintval();
  constexpr uint64_t INF_B64 = FPBits::inf().uintval();
  constexpr uint64_t MAX_NORMAL_B64 = FPBits::max_normal().uintval();
  constexpr uint64_t MIN_SUBNORMAL_B64 = FPBits::min_subnormal().uintval();

  uint64_t x_u = cpp::bit_cast<uint64_t>(x);
  uint64_t x_abs = x_u & ABS_MASK;
  bool is_neg = (x_u >> 63) != 0;

#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  rounding = FE_TONEAREST;
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY

  uint32_t x_e = static_cast<uint32_t>(x_abs >> FPBits::FRACTION_LEN);

  // The common range has 2^-54 <= |x| < 1024.
  if (LIBC_UNLIKELY(x_e - SMALL_EXP_BOUND >=
                    LARGE_EXP_BOUND - SMALL_EXP_BOUND)) {
    // |x| < 2^-54: round 2^x to 1 or a neighboring value.
    if (x_e < SMALL_EXP_BOUND) {
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
      uint64_t result = ONE_B64;
      if (x_abs && rounding == FE_UPWARD && !is_neg)
        ++result;
      if (x_abs && (rounding == FE_DOWNWARD || rounding == FE_TOWARDZERO) &&
          is_neg)
        --result;
      return cpp::bit_cast<double>(result);
#else
      return cpp::bit_cast<double>(ONE_B64);
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    }
    // |x| > inf: quiet a NaN without changing its payload.
    if (x_abs > INF_B64)
      return cpp::bit_cast<double>(x_u |
                                   (uint64_t(1) << (FPBits::FRACTION_LEN - 1)));
    // x >= 1024 or x = +infinity.
    if (!is_neg) {
      uint64_t result = x_abs != INF_B64 && (rounding == FE_DOWNWARD ||
                                             rounding == FE_TOWARDZERO)
                            ? MAX_NORMAL_B64
                            : INF_B64;
      return cpp::bit_cast<double>(result);
    }
    // x <= -1075 or x = -inf.
    if (x_abs >= UNDERFLOW_BOUND) {
      uint64_t result =
          x_abs != INF_B64 && rounding == FE_UPWARD ? MIN_SUBNORMAL_B64 : 0;
      return cpp::bit_cast<double>(result);
    }
  }

  int exponent = static_cast<int>(x_e) - FPBits::EXP_BIAS;
  uint64_t sig = ((x_abs & FPBits::FRACTION_MASK) << 11) | (uint64_t(1) << 63);
  uint64_t result =
      exp2_eval_bits(is_neg, exponent, Frac128({0, sig}), rounding);

  return cpp::bit_cast<double>(result);
}

} // namespace static_rounding

namespace integer_eval {

// Integer-only, round-to-nearest-even implementation of exp2
LIBC_ALWAYS_INLINE double exp2(double x) {
  return static_rounding::exp2(x, FE_TONEAREST);
}

} // namespace integer_eval

} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_EXP2_INTEGER_EVAL_H
