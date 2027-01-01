//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Shared constants and helpers for double-precision erf implementations.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_ERF_UTILS_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_ERF_UTILS_H

#include "hdr/fenv_macros.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/except_value_utils.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace erf_internal {

// Bound constants on |x| (biased exponent and mantissa bits):
// - SMALL_CR_BOUND: 2^-61, below which
//   |erf(x) - (2 / sqrt(pi)) * x| / |erf(x)| ~ x^2 / 3 < 2^-123.5
//   (the hardest-to-round small input needs 108 bits).
LIBC_INLINE_VAR constexpr uint64_t SMALL_CR_BOUND = 0x3c20'0000'0000'0000ULL;

// - SAT_BOUND: smallest positive double where erf(x) > 1 - 2^-54:
//   erf(0x1.7afb48dc96626p+2) = 1 - 0x1.000000000836ep-54 < 1 - 2^-54
//   erf(0x1.7afb48dc96627p+2) = 1 - 0x1.ffffffffd34e4p-55 > 1 - 2^-54.
LIBC_INLINE_VAR constexpr uint64_t SAT_BOUND = 0x4017'afb4'8dc9'6627ULL;

// Return round(|x| * 2^SCALE_BITS) via integer bit extraction, independent of
// the floating-point rounding mode, assuming |x| < 2^(52 - SCALE_BITS).
template <unsigned SCALE_BITS>
LIBC_ALWAYS_INLINE unsigned round_scaled_index(uint64_t x_abs) {
  using FPBits = fputil::FPBits<double>;
  constexpr unsigned MIN_EXP = FPBits::EXP_BIAS - SCALE_BITS - 1U;
  constexpr unsigned SHIFT_BASE =
      FPBits::EXP_BIAS + FPBits::FRACTION_LEN - SCALE_BITS - 1U;
  unsigned exp_b = static_cast<unsigned>(x_abs >> FPBits::FRACTION_LEN);
  uint64_t sig =
      (x_abs & FPBits::FRACTION_MASK) | (1ULL << FPBits::FRACTION_LEN);
  return (exp_b < MIN_EXP) ? 0U
                           : static_cast<unsigned>(
                                 ((sig >> (SHIFT_BASE - exp_b)) + 1ULL) >> 1);
}

// Handle |x| >= SAT_BOUND (saturation, +-inf, and NaN):
LIBC_COLD LIBC_NOINLINE LIBC_INLINE double erf_exceptional(double x) {
  using FPBits = fputil::FPBits<double>;
  FPBits xbits(x);

  if (xbits.is_nan()) {
    if (xbits.is_signaling_nan()) {
      fputil::raise_except_if_required(FE_INVALID);
      return FPBits::quiet_nan().get_val();
    }
    return x + x;
  }

  if (xbits.is_inf())
    return xbits.is_neg() ? -1.0 : 1.0;

  return fputil::round_result_slightly_toward_zero(xbits.is_neg() ? -1.0 : 1.0);
}

} // namespace erf_internal
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_ERF_UTILS_H
