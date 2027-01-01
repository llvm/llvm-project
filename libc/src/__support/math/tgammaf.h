//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Implementation of the tgammaf function, which computes the gamma function
/// for single precision.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_TGAMMAF_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_TGAMMAF_H

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "hdr/stdint_proxy.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/NearestIntegerOperations.h"
#include "src/__support/FPUtil/except_value_utils.h"
#include "src/__support/FPUtil/is_integer.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {

LIBC_INLINE float tgammaf(float x) {
  using FPBits = fputil::FPBits<float>;
  FPBits x_bits(x);
  uint32_t x_abs_uint = x_bits.abs().uintval();

  // We first check for NaN
  if (LIBC_UNLIKELY(x_bits.is_nan())) {
    // If it is a signaling NaN, then we raise an FE_INVALID exception
    // and return a quiet NaN
    if (x_bits.is_signaling_nan()) {
      fputil::raise_except_if_required(FE_INVALID);
      return FPBits::quiet_nan().get_val();
    }
    // If not, just return the NaN
    return x;
  }

  // tgamma(+Inf) = +Inf
  if (LIBC_UNLIKELY(x_bits.is_inf() && x_bits.is_pos()))
    return x;

  // tgamma(x) ~ 1 / x near 0, so it overflows for |x| <= 2^-128.
  constexpr uint32_t TINY_ABS_BOUND = 0x00200000; // 0x1p-128
  if (LIBC_UNLIKELY(x_abs_uint <= TINY_ABS_BOUND)) {
    // tgamma has a pole at 0, tgamma(+-0) = +-Inf.
    // We compare the bits instead of x == 0.0f, since the latter is also true
    // for denormal inputs when DAZ is set.
    if (x_abs_uint == 0U) {
      fputil::set_errno_if_required(ERANGE);
      fputil::raise_except_if_required(FE_DIVBYZERO);
      return FPBits::inf(x_bits.sign()).get_val();
    }

    // x = 2^-128 is the exception, since tgamma(2^-128) = 2^128 - 0.577...
    // lies strictly between FLT_MAX and 2^128. So it only overflows in RN and
    // RU, and the result is FLT_MAX in RD and RZ.
    // FLT_MAX + 0x1.8p103 lies in the same rounding interval, so we let the
    // addition pick the result and raise the exceptions.
    if (x_abs_uint == TINY_ABS_BOUND && x_bits.is_pos()) {
      float max_normal = FPBits::max_normal().get_val();
      LIBC_DO_NOT_OPTIMIZE(max_normal);
      float res = max_normal + 0x1.8p103f;
      if (FPBits(res).is_inf())
        fputil::set_errno_if_required(ERANGE);
      return res;
    }

    return fputil::set_overflow<float>(x_bits.sign());
  }

  if (x_bits.is_pos()) {
    // tgamma(x) overflows float for x >= 35.0401.
    constexpr uint32_t OVERFLOW_BOUND = 0x420C2910; // 0x1.18522p5 = 35.0401
    if (LIBC_UNLIKELY(x_abs_uint >= OVERFLOW_BOUND))
      return fputil::set_overflow<float>();
  } else {
    // tgamma has poles at all negative integers, where the left and the right
    // limits have opposite signs. So these are domain errors, same as -Inf.
    if (LIBC_UNLIKELY(x_bits.is_inf() || fputil::is_integer(x))) {
      fputil::set_errno_if_required(EDOM);
      fputil::raise_except_if_required(FE_INVALID);
      return FPBits::quiet_nan().get_val();
    }

    // For the non-integers x < -42, |tgamma(x)| < 2^-151 is less than half of
    // the smallest denormal, so it underflows in all rounding modes.
    constexpr uint32_t UNDERFLOW_ABS_BOUND = 0x42280000; // 0x1.5p5 = 42.0
    if (LIBC_UNLIKELY(x_abs_uint > UNDERFLOW_ABS_BOUND)) {
      // tgamma(x) changes sign at every pole, and it is negative when floor(x)
      // is odd. It is safe to cast to int here, because all floats with
      // |x| >= 2^23 are integers, which are already handled above.
      int x_floor = static_cast<int>(fputil::floor(x));
      return fputil::set_underflow<float>((x_floor & 1) ? Sign::NEG
                                                        : Sign::POS);
    }
  }

  // TODO: Implement tgammaf for the remaining inputs in -42.0 < x < 35.0401.
  return 0.0f;
}

} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_TGAMMAF_H
