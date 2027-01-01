//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Float32 implementation of tgammaf, evaluated in double precision.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_TGAMMAF_DOUBLE_EVAL_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_TGAMMAF_DOUBLE_EVAL_H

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
namespace double_eval {

LIBC_INLINE float tgammaf(float x) {
  using FPBits = fputil::FPBits<float>;
  FPBits x_bits(x);
  uint32_t x_abs_uint = x_bits.abs().uintval();

  if (LIBC_UNLIKELY(x_bits.is_nan())) {
    if (x_bits.is_signaling_nan()) {
      fputil::raise_except_if_required(FE_INVALID);
      return FPBits::quiet_nan().get_val();
    }
    return x;
  }

  // tgamma(+Inf) = +Inf
  if (LIBC_UNLIKELY(x_bits.is_inf() && x_bits.is_pos()))
    return x;

  // tgamma(x) ~ 1/x overflows for |x| <= 2^-128.
  constexpr uint32_t TINY_ABS_BOUND = 0x00200000; // 0x1p-128
  if (LIBC_UNLIKELY(x_abs_uint <= TINY_ABS_BOUND)) {
    // tgamma(+-0) = +-Inf
    // Compare bits, since x == 0.0f also matches denormals under DAZ.
    if (x_abs_uint == 0U) {
      fputil::set_errno_if_required(ERANGE);
      fputil::raise_except_if_required(FE_DIVBYZERO);
      return FPBits::inf(x_bits.sign()).get_val();
    }

    // tgamma(2^-128) is just below 2^128, so it only overflows in RN and RU.
    if (x_abs_uint == TINY_ABS_BOUND && x_bits.is_pos()) {
      float max_normal = FPBits::max_normal().get_val();
      LIBC_DO_NOT_OPTIMIZE(max_normal);
      // This sum rounds the same way as tgamma(2^-128) in every mode.
      float res = max_normal + 0x1.8p103f;
      if (FPBits(res).is_inf())
        fputil::set_errno_if_required(ERANGE);
      return res;
    }

    return fputil::set_overflow<float>(x_bits.sign());
  }

  if (x_bits.is_pos()) {
    constexpr uint32_t OVERFLOW_BOUND = 0x420C2910; // 0x1.18522p5 = 35.0401
    if (LIBC_UNLIKELY(x_abs_uint >= OVERFLOW_BOUND))
      return fputil::set_overflow<float>();
  } else {
    // -Inf and negative integers are domain errors.
    if (LIBC_UNLIKELY(x_bits.is_inf() || fputil::is_integer(x))) {
      fputil::set_errno_if_required(EDOM);
      fputil::raise_except_if_required(FE_INVALID);
      return FPBits::quiet_nan().get_val();
    }

    // |tgamma(x)| < 2^-151 underflows in all rounding modes.
    constexpr uint32_t UNDERFLOW_ABS_BOUND = 0x42280000; // 0x1.5p5 = 42.0
    if (LIBC_UNLIKELY(x_abs_uint > UNDERFLOW_ABS_BOUND)) {
      // tgamma(x) is negative when floor(x) is odd.
      int x_floor = static_cast<int>(fputil::floor(x));
      return fputil::set_underflow<float>((x_floor & 1) ? Sign::NEG
                                                        : Sign::POS);
    }
  }

  // TODO: Implement tgammaf for the remaining inputs in -42.0 < x < 35.0401.
  return 0.0f;
}

} // namespace double_eval
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_TGAMMAF_DOUBLE_EVAL_H
