//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Common utilities for double-precision pow(x, y).
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_POW_UTILS_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_POW_UTILS_H

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "src/__support/CPP/bit.h"
#include "src/__support/CPP/optional.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/double_double.h"
#include "src/__support/FPUtil/except_value_utils.h"
#include "src/__support/FPUtil/fp_bitwise.h"
#include "src/__support/FPUtil/is_integer.h"
#include "src/__support/FPUtil/multiply_add.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/macros/properties/cpu_features.h"
#include "src/__support/math/common_constants.h"
#include "src/__support/math/log_constants.h"
#include "src/__support/sign.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace pow_internal {

using FPBits = fputil::FPBits<double>;
using fputil::DoubleDouble;

// Bit masks for extracting m_x in [1, 2):
LIBC_BIT_CAST_CONSTEXPR_VAR double MANT_MASK =
    cpp::bit_cast<double>(FPBits::FRACTION_MASK);
LIBC_BIT_CAST_CONSTEXPR_VAR double ONE_MASK =
    cpp::bit_cast<double>(FPBits::one().uintval());

// Compute dx = RD[idx_x] * m_x - 1 exactly for positive normal x
// (x_u = bit_cast<uint64_t>(x)), with -2^-8 <= dx < 2^-7 (!SMALL, idx_x =
// (x_u >> 45) & 0x7f) or -35/1024 <= dx <= 1/32 (SMALL, idx_x = (((x_u >> 47)
// & 0x1f) + 1) >> 1).
// mant_mask and one_mask must equal MANT_MASK and ONE_MASK.
template <bool SMALL = false>
LIBC_ALWAYS_INLINE double
compute_dx([[maybe_unused]] double x, [[maybe_unused]] uint64_t x_u,
           unsigned idx_x, [[maybe_unused]] double mant_mask = MANT_MASK,
           [[maybe_unused]] double one_mask = ONE_MASK) {
  if constexpr (TargetCpuHasFma<double>::VALUE) {
    double x_frac = fputil::fp_and(x, mant_mask);
    double m_x = fputil::fp_or(x_frac, one_mask);
    if constexpr (SMALL)
      return fputil::multiply_sub(log_internal::RD_SMALL[idx_x], m_x, one_mask);
    else
      return fputil::multiply_sub(common_constants_internal::RD[idx_x], m_x,
                                  one_mask);
  } else {
    // Without FMA, compute k = mant_x * rd - 2^SHIFT in integer arithmetic
    // (exact, since dx = k * 2^-SHIFT with |k| < 2^53), biased by +2^54 so
    // u = k + 2^54 is unsigned. Then split u into low and high 32-bit parts:
    //   d_lo = (2^52 + u_lo) * 2^-SHIFT
    //   d_hi = (2^84 + u_hi * 2^32) * 2^-SHIFT
    //   BIAS = (2^84 + 2^52 + 2^54) * 2^-SHIFT
    // so (d_hi - BIAS) + d_lo = k * 2^-SHIFT is exact for all rounding modes.
    constexpr int SHIFT = SMALL ? 58 : 60;
    constexpr uint64_t OFFSET = (uint64_t(1) << SHIFT) - (uint64_t(1) << 54);
    uint64_t mant_x =
        (x_u & FPBits::FRACTION_MASK) | (uint64_t(1) << FPBits::FRACTION_LEN);
    uint64_t rd;
    if constexpr (SMALL)
      rd = log_internal::RD_SMALL_K[idx_x];
    else
      rd = log_internal::RD_K[idx_x];
    uint64_t u = mant_x * rd - OFFSET;
    constexpr uint64_t LO_EXP = static_cast<uint64_t>(1023 + 52 - SHIFT) << 52;
    constexpr uint64_t HI_EXP = static_cast<uint64_t>(1023 + 84 - SHIFT) << 52;
    LIBC_BIT_CAST_CONSTEXPR_VAR double BIAS =
        cpp::bit_cast<double>(HI_EXP | (uint64_t(5) << 20));
    double d_lo = cpp::bit_cast<double>(LO_EXP | static_cast<uint32_t>(u));
    double d_hi = cpp::bit_cast<double>(HI_EXP | (u >> 32));
    return (d_hi - BIAS) + d_lo;
  }
}

// Compute s.hi + s.lo ~ dx - 0.5 * dx^2, assuming |dx| <= 1/32.
// With FMA, |err| <= 2^-105 * |dx| for all rounding modes; without FMA,
// |err| <= 2^-78 * dx^2 for all rounding modes.
LIBC_ALWAYS_INLINE DoubleDouble compute_dx_mhalf_dx2(double dx) {
  if constexpr (TargetCpuHasFma<double>::VALUE) {
    double mhalf_dx = -0.5 * dx;
    double s_hi = fputil::multiply_add(mhalf_dx, dx, dx);
    LIBC_DO_NOT_OPTIMIZE_ROUNDING(s_hi);
    double s_lo = fputil::multiply_add(mhalf_dx, dx, dx - s_hi);
    return {s_lo, s_hi};
  } else {
    LIBC_BIT_CAST_CONSTEXPR_VAR double HI_MASK =
        cpp::bit_cast<double>(~((uint64_t(1) << 27) - 1));
    double dx_hi = fputil::fp_and(dx, HI_MASK);
    double dx_lo = dx - dx_hi;
    double mhalf_dx_hi = -0.5 * dx_hi;
    double sq_hi = mhalf_dx_hi * dx_hi; // exact
    double mhalf_dx_lo = -0.5 * dx_lo;
    double sq_lo = mhalf_dx_lo * (dx + dx_hi);
    DoubleDouble s = fputil::exact_add(dx, sq_hi);
    s.lo += sq_lo;
    return s;
  }
}

// Check if x^y = +-2^(e_x * y) is an exact power of 2 in [-1074, -1022]
// (including min normal 2^-1022 to avoid spurious underflow/ERANGE).
// Assumes exact integer e_x in [-1074, 1023] and 52-bit mantissa x_mant.
LIBC_ALWAYS_INLINE cpp::optional<double>
try_exact_subnormal_pow2(double y, double e_x, uint64_t x_mant, bool is_neg) {
  if (LIBC_UNLIKELY(x_mant == 0)) {
    // Since |e_x| <= 1074 has precision <= 11 <= 52, mul_dd(e_x, y) is exact
    // for all rounding modes (with or without FMA).
    DoubleDouble ex_y = fputil::mul_dd</*ACCURATE=*/true>(e_x, y);
    if (ex_y.lo == 0.0 && ex_y.hi >= -1074.0 && ex_y.hi <= -1022.0 &&
        fputil::is_integer(ex_y.hi)) {
      int k = static_cast<int>(ex_y.hi);
      int bit_idx = k + 1074;
      uint64_t mant_bit = uint64_t(1) << bit_idx;
      uint64_t sign_bit = is_neg ? FPBits::SIGN_MASK : 0ULL;
      uint64_t bits = sign_bit | mant_bit;
      return FPBits(bits).get_val();
    }
  }
  return cpp::nullopt;
}

// Return true if x or y falls outside the fast path (positive normal x != 1
// with 2^-64 <= |y| < 2^62, plus special-input prefilters when CHECK_SPECIAL is
// enabled). Expects unmasked x_exp = x_u >> 52 so negative x fails the range
// check.
template <bool CHECK_SPECIAL>
LIBC_ALWAYS_INLINE bool is_exceptional_pow_input(uint64_t x_u, uint32_t x_exp,
                                                 uint64_t y_u) {
  constexpr uint32_t Y_EXP_MIN = 0x3bfU; // biased exponent of 2^-64
  constexpr uint32_t Y_EXP_MAX = 0x43dU; // biased exponent of 2^62

  bool is_special;
  if constexpr (CHECK_SPECIAL) {
    // - x in {0, +-1, 2^k, 10, +-inf}: low 50 mantissa bits are 0.
    // - y in {0, 0.5, +-1, 2, +-inf}: all 52 mantissa bits are 0.
    is_special = ((x_u << 14) == 0) | ((y_u << 12) == 0);
  } else {
    is_special = (x_u == FPBits::one().uintval());
  }

  uint32_t y_exp = static_cast<uint32_t>(y_u >> FPBits::FRACTION_LEN) & 0x7ffU;
  bool x_not_pos_normal = (x_exp - 1U) >= 2046U;
  bool y_out_of_range = (y_exp - Y_EXP_MIN) >= (Y_EXP_MAX - Y_EXP_MIN);
  return is_special | x_not_pos_normal | y_out_of_range;
}

// Upper bound for y = 1075 / |log2(1 - 2^(-53))|, generated by Sollya:
// > y = round(-1075 / log2(1 - 2^(-53)), D, RU);
// > y;
// 0x1.74910d52d3052p62
// > printdouble(y);
// 0x43d74910d52d3052
LIBC_INLINE_VAR constexpr uint64_t Y_UPPER_BOUND = 0x43d7'4910'd52d'3052ULL;
// Lower bound for y = 2^(-54) / 1074, generated by Sollya:
// > y = round(2^(-54) / 1074, D, RD);
// > y;
// 0x1.e829f39aef509p-65
// > printdouble(y);
// 0x3bee829f39ae'f509
LIBC_INLINE_VAR constexpr uint64_t Y_LOWER_BOUND = 0x3bee'829f'39ae'f509ULL;

// Return value of check_exceptional_cases:
// - state == 0: val is the final pow(x, y) result.
// - state != 0 (EXCEPTIONAL_CONTINUE_BIT is set so state != 0 even when
//   x_mant == 0 and !is_neg): val is e_x, state & FRACTION_MASK is x_mant, and
//   (state & EXCEPTIONAL_NEG_BIT) != 0 indicates a negative output.
LIBC_INLINE_VAR constexpr uint64_t EXCEPTIONAL_CONTINUE_BIT = uint64_t(1) << 62;
LIBC_INLINE_VAR constexpr uint64_t EXCEPTIONAL_NEG_BIT = uint64_t(1) << 63;

struct ExceptionalResult {
  double val;
  uint64_t state;
};

// Handle infinities, NaNs, zeros, small/large y, subnormal x, and negative x.
// When state != 0, |x| has been normalized to 2^e_x * (1 + x_mant * 2^-52)
// with integer e_x in [-1074, 1023], |x| != 1, and
// Y_LOWER_BOUND < |y| < Y_UPPER_BOUND.
LIBC_ALWAYS_INLINE ExceptionalResult check_exceptional_cases(double x,
                                                             double y) {
  FPBits xbits(x), ybits(y);
  bool x_sign = xbits.sign() == Sign::NEG;
  bool y_sign = ybits.sign() == Sign::NEG;

  FPBits x_abs = xbits.abs();
  FPBits y_abs = ybits.abs();
  uint64_t x_a = x_abs.uintval();
  uint64_t y_a = y_abs.uintval();

  // If x or y is signaling NaN. Test for any NaN first so common exceptional
  // inputs only pay for the cheaper check.
  if (LIBC_UNLIKELY(x_abs.is_nan() || y_abs.is_nan())) {
    if (x_abs.is_signaling_nan() || y_abs.is_signaling_nan()) {
      fputil::raise_except_if_required(FE_INVALID);
      return {FPBits::quiet_nan().get_val(), 0};
    }
  }

  if (x == 1.0 || y == 0.0)
    return {1.0, 0};

  if (y == 1.0)
    return {x, 0};

  // |y| >= ceil_double(-1075 / log2(1 - 2^-53)) (including +-Inf and qNaN).
  if (y_a >= Y_UPPER_BOUND) {
    if (y_a > FPBits::inf().uintval())
      return {y, 0};
    if (x_a > FPBits::inf().uintval())
      return {x, 0};
    // pow(+-1, +-Inf) = 1.0, and finite |y| >= 2^62 is an even integer.
    if (x_a == FPBits::one().uintval())
      return {1.0, 0};
    if (y_a == FPBits::inf().uintval()) {
      return {((x_a < FPBits::one().uintval()) == y_sign)
                  ? FPBits::inf().get_val()
                  : 0.0,
              0};
    }
    // Finite |y| >= Y_UPPER_BOUND is an even integer >= 2^62.
    if (x == 0.0) {
      if (y_sign) {
        fputil::set_errno_if_required(ERANGE);
        fputil::raise_except_if_required(FE_DIVBYZERO);
        return {FPBits::inf().get_val(), 0};
      }
      return {0.0, 0};
    }
    if (x_a == FPBits::inf().uintval())
      return {y_sign ? 0.0 : FPBits::inf().get_val(), 0};
    if ((x_a < FPBits::one().uintval()) == y_sign)
      return {fputil::set_overflow<double>(Sign::POS), 0};
    return {fputil::set_underflow<double>(Sign::POS), 0};
  }

  // y is finite and non-zero.
  if (x_a > FPBits::inf().uintval())
    return {x, 0};

  // x is finite or +-inf; handle negative bases:
  bool is_neg = false;
  if (x_sign) {
    if (fputil::is_integer(y)) {
      x = -x;
      if (fputil::is_odd_integer(y))
        is_neg = true;
    } else if (x != 0.0 && x_a < FPBits::inf().uintval()) {
      // pow(negative, non-integer) = NaN
      fputil::set_errno_if_required(EDOM);
      fputil::raise_except_if_required(FE_INVALID);
      return {FPBits::quiet_nan().get_val(), 0};
    }
  }

  // x = +-0:
  if (x == 0.0) {
    if (y_sign) {
      // pow(0, negative number) = inf
      fputil::set_errno_if_required(ERANGE);
      fputil::raise_except_if_required(FE_DIVBYZERO);
      return {FPBits::inf(is_neg ? Sign::NEG : Sign::POS).get_val(), 0};
    }
    // pow(0, positive number) = 0
    return {is_neg ? -0.0 : 0.0, 0};
  }

  // x = +-1:
  if (x == 1.0)
    return {is_neg ? -1.0 : 1.0, 0};

  // x = +-inf:
  if (x_a == FPBits::inf().uintval()) {
    if (y_sign)
      return {is_neg ? -0.0 : 0.0, 0};
    return {FPBits::inf(is_neg ? Sign::NEG : Sign::POS).get_val(), 0};
  }

  // Small |y| <= Y_LOWER_BOUND: pow(x, y) is within 2^-54 of 1.0.
  if (y_a <= Y_LOWER_BOUND) {
#if defined(LIBC_MATH_HAS_NO_EXCEPT) &&                                        \
    defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY)
    return {1.0, 0};
#else
    volatile double one = 1.0;
    volatile double eps =
        ((x_a < FPBits::one().uintval()) == !y_sign) ? -0x1.0p-100 : 0x1.0p-100;
    return {one + eps, 0};
#endif // LIBC_MATH_HAS_NO_EXCEPT && LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  }

  // Normalize subnormal inputs in integer arithmetic so compilers cannot
  // speculate an FP scaling multiply on large |x| and raise spurious
  // FE_OVERFLOW.
  if (x_a < FPBits::min_normal().uintval()) {
    int lz = cpp::countl_zero(x_a) - (64 - FPBits::FRACTION_LEN - 1);
    uint64_t x_mant = (x_a << lz) & FPBits::FRACTION_MASK;
    return {static_cast<double>(1 - FPBits::EXP_BIAS - lz),
            x_mant | EXCEPTIONAL_CONTINUE_BIT |
                (is_neg ? EXCEPTIONAL_NEG_BIT : 0ULL)};
  }

  FPBits x_pos(x);
  return {static_cast<double>(x_pos.get_exponent()),
          x_pos.get_mantissa() | EXCEPTIONAL_CONTINUE_BIT |
              (is_neg ? EXCEPTIONAL_NEG_BIT : 0ULL)};
}

} // namespace pow_internal
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_POW_UTILS_H
