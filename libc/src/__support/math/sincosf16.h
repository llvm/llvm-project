//===-- Implementation header for sincosf16 ---------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_SINCOSF16_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_SINCOSF16_H

#include "include/llvm-libc-macros/float16-macros.h"

#ifdef LIBC_TYPES_HAS_FLOAT16

#include "sincosf16_utils.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/cast.h"
#include "src/__support/FPUtil/multiply_add.h"
#include "src/__support/math/cosf16.h"
#include "src/__support/math/sinf16.h"

namespace LIBC_NAMESPACE_DECL {

namespace math {

LIBC_INLINE void sincosf16(float16 x, float16 *sinp, float16 *cosp) {
  using FPBits = fputil::FPBits<float16>;
  FPBits xbits(x);

  uint16_t x_u = xbits.uintval();
  uint16_t x_abs = x_u & 0x7fff;
  float xf = x;

  // Range reduction:
  // For |x| > pi/32, we perform range reduction as follows:
  // Find k and y such that:
  //   x = (k + y) * pi/32
  //   k is an integer, |y| < 0.5
  //
  // This is done by performing:
  //   k = round(x * 32/pi)
  //   y = x * 32/pi - k
  //
  // Once k and y are computed, we then deduce the answer by the cosine of sum
  // formula:
  //   cos(x) = cos((k + y) * pi/32)
  //          = cos(k * pi/32) * cos(y * pi/32) -
  //            sin(k * pi/32) * sin(y * pi/32)

  // 1. x == 0
  if (LIBC_UNLIKELY(xf == 0.0f)) {
    *cosp = fputil::cast<float16>(1.0f);
    *sinp = x;
    return;
  }

  // 2. x == inf or NaN
  if (xbits.is_inf_or_nan()) {
    if (xbits.is_signaling_nan()) {
      fputil::raise_except_if_required(FE_INVALID);
      *cosp = *sinp = FPBits::quiet_nan().get_val();
      return;
    }

    if (xbits.is_inf()) {
      fputil::set_errno_if_required(EDOM);
      fputil::raise_except_if_required(FE_INVALID);
    }

    *cosp = *sinp = x + FPBits::quiet_nan().get_val();
    return;
  }

  float sin_k, cos_k, sin_y, cosm1_y;
  sincosf16_internal::sincosf16_eval(xf, sin_k, cos_k, sin_y, cosm1_y);

  // 3. Calculate cos:
  // Since, cosm1_y = cos_y - 1, therefore:
  //   cos(x) = cos_k * cos_y - sin_k * sin_y
  //          = cos_k * (cos_y - 1 + 1) - sin_k * sin_y
  //          = cos_k * cosm1_y - sin_k * sin_y + cos_k
  *cosp = fputil::cast<float16>(fputil::multiply_add(
      cos_k, cosm1_y, fputil::sub_multiply(cos_k, sin_k, sin_y)));

  // 4. Calculate sin.
  // 4a. case if x is very small:
  // Note: Run special case first since normal case may set errno and then
  // be overwritten by special case, so the errno would be inaccurate.

  // Exhaustive tests show that for |x| <= 0x1.f4p-11, 1ULP rounding errors
  // occur. To fix this, the following apply:
  if (LIBC_UNLIKELY(x_abs <= 0x13d0)) {

#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    int rounding = fputil::quick_get_round();
    // When x > 0, and rounding upward, sin(x) == x.
    // When x < 0, and rounding downward, sin(x) == x.
    if ((rounding == FE_UPWARD && xbits.is_pos()) ||
        (rounding == FE_DOWNWARD && xbits.is_neg())) {
      *sinp = x;
      return;
    }

    // When x < 0, and rounding upward, sin(x) == (x - 1ULP)
    if (rounding == FE_UPWARD && xbits.is_neg()) {
      x_u--;
      *sinp = FPBits(x_u).get_val();
      return;
    }
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY

    // TODO: what about the case with rounding nearest and we're in here?
    // Previously, it's an UB
  }

  // 4b. Calculate sin normally:
  // Since, cosm1_y = cos_y - 1, therefore:
  //   sin(x) = cos_k * sin_y + sin_k + (cosm1_y * sin_k)
  *sinp = fputil::cast<float16>(fputil::multiply_add(
      sin_y, cos_k, fputil::multiply_add(cosm1_y, sin_k, sin_k)));

#ifndef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
  bool x_sign = x_u >> 15;
  // 5a. Fix sin if x is in the sinp table
  if (auto r = sinf16_internal::SINF16_EXCEPTS.lookup_odd(x_abs, x_sign);
      LIBC_UNLIKELY(r.has_value()))
    *sinp = r.value();

  // 5b. fix cos if x is in the cosp table
  if (auto r = cosf16_internal::COSF16_EXCEPTS.lookup(x_abs);
      LIBC_UNLIKELY(r.has_value()))
    *cosp = r.value();
#endif // !LIBC_MATH_HAS_SKIP_ACCURATE_PASS
}

} // namespace math

} // namespace LIBC_NAMESPACE_DECL

#endif // LIBC_TYPES_HAS_FLOAT16

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_SINCOSF16_H
