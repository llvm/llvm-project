//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the implementation of the pownbf16 function.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_POWNBF16_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_POWNBF16_H

#include "common_constants.h"
#include "exp10f_utils.h"
#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "hdr/stdint_proxy.h"
#include "src/__support/CPP/bit.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/bfloat16.h"
#include "src/__support/FPUtil/cast.h"
#include "src/__support/FPUtil/multiply_add.h"
#include "src/__support/FPUtil/nearest_integer.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"

namespace LIBC_NAMESPACE_DECL {

namespace math {

namespace pownbf16_impl {
LIBC_INLINE double exp2_range_reduced(double x) {
  // k = round(x * 32)  => (hi + mid) * 2^5
  double kf = fputil::nearest_integer(x * 32.0);
  int k = static_cast<int>(kf);
  // dx = lo = x - (hi + mid) = x - k * 2^(-5)
  double dx = fputil::multiply_add(-0x1.0p-5, kf, x); // -2^-5 * k + x

  // hi = k >> MID_BITS
  // exp_hi = hi shifted into double exponent field
  int64_t hi = static_cast<int64_t>(k >> ExpBase::MID_BITS);
  int64_t exp_hi = static_cast<int64_t>(
      static_cast<uint64_t>(hi) << fputil::FPBits<double>::FRACTION_LEN);

  // mh_bits = bits for 2^hi * 2^mid  (lookup contains base bits for 2^mid)
  int tab_index = k & ExpBase::MID_MASK; // mid index in [0, 31]
  int64_t mh_bits = ExpBase::EXP_2_MID[tab_index] + exp_hi;

  // mh = 2^(hi + mid)
  double mh = fputil::FPBits<double>(static_cast<uint64_t>(mh_bits)).get_val();

  // Degree-5 polynomial approximating (2^x - 1)/x generating by Sollya with:
  // > P = fpminimax((2^x - 1)/x, 5, [|D...|], [-1/32. 1/32]);
  constexpr double COEFFS[5] = {0x1.62e42fefa39efp-1, 0x1.ebfbdff8131c4p-3,
                                0x1.c6b08d7061695p-5, 0x1.3b2b1bee74b2ap-7,
                                0x1.5d88091198529p-10};

  double dx_sq = dx * dx;
  double c1 = fputil::multiply_add(dx, COEFFS[0], 1.0); // 1 + ln2*dx
  double c2 =
      fputil::multiply_add(dx, COEFFS[2], COEFFS[1]); // COEFF1 + COEFF2*dx
  double c3 =
      fputil::multiply_add(dx, COEFFS[4], COEFFS[3]); // COEFF3 + COEFF4*dx
  double p = fputil::multiply_add(dx_sq, c3, c2);     // c2 + c3*dx^2

  // 2^x = 2^(hi+mid) * 2^dx
  //     ≈ mh * (1 + dx * P(dx))
  //     = mh + (mh * dx) * P(dx)
  double result = fputil::multiply_add(p, dx_sq * mh, c1 * mh);

  return result;
}
} // namespace pownbf16_impl

// 0.5 ULP correct rounding of bfloat16 needs the ~2^-52 precision of double
// to survive the final double->bfloat16 rounding across all rounding modes.
LIBC_INLINE bfloat16 pownbf16(bfloat16 x, intmax_t n) {
  using namespace pownbf16_impl;
  using namespace common_constants_internal;
  using FPBits = fputil::FPBits<bfloat16>;

  FPBits xbits(x);
  bool x_sign = xbits.is_neg();
  FPBits x_abs = xbits.abs();

  uint16_t x_u = xbits.uintval();
  uint16_t x_a = x_abs.uintval();
  bool result_sign = false;
  bool n_is_odd = (static_cast<uintmax_t>(n) & 1U) != 0;

  ///////// BEGIN - Check exceptional cases ////////////////////////////////////

  // pown(x, 0) = 1 for all x, including signaling NaN.
  if (LIBC_UNLIKELY(n == 0))
    return FPBits::one().get_val();

  // pown(sNaN, n) = qNaN + FE_INVALID for n != 0.
  if (LIBC_UNLIKELY(xbits.is_signaling_nan())) {
    fputil::raise_except_if_required(FE_INVALID);
    return FPBits::quiet_nan().get_val();
  }

  if (LIBC_UNLIKELY(x_a == FPBits::one().uintval() || xbits.is_nan() ||
                    x_a == 0U || x_a >= FPBits::inf().uintval() ||
                    x_a < FPBits::min_normal().uintval())) {
    // pown(1, n) = 1
    if (x_u == FPBits::one().uintval()) {
      return FPBits::one().get_val();
    }

    // pown(-1, n) = -1 for odd n, +1 for even n
    if (x_u == FPBits::one(Sign::NEG).uintval()) {
      return FPBits::one(n_is_odd ? Sign::NEG : Sign::POS).get_val();
    }

    // pown(NaN, n) = NaN (for n != 0)
    if (xbits.is_nan()) {
      return x;
    }

    // pown(+-0, n) cases
    if (xbits.is_zero()) {
      bool out_is_neg = x_sign && n_is_odd;
      if (n < 0) {
        // pown(+-0, negative) = +-inf and raise FE_DIVBYZERO
        fputil::set_errno_if_required(ERANGE);
        fputil::raise_except_if_required(FE_DIVBYZERO);
        return FPBits::inf(out_is_neg ? Sign::NEG : Sign::POS).get_val();
      }
      // pown(+-0, positive) = +-0
      return FPBits::zero(out_is_neg ? Sign::NEG : Sign::POS).get_val();
    }

    // pown(+-inf, n) cases
    if (xbits.is_inf()) {
      bool out_is_neg = x_sign && n_is_odd;
      if (n < 0) {
        // pown(+-inf, negative) = +-0
        return FPBits::zero(out_is_neg ? Sign::NEG : Sign::POS).get_val();
      }
      // pown(+-inf, positive) = +-inf
      return FPBits::inf(out_is_neg ? Sign::NEG : Sign::POS).get_val();
    }
  }

  result_sign = x_sign && n_is_odd;

  // Fast path for small integer exponents: 1 <= |n| <= 7
  if (n >= -7 && n <= 7) {
    uintmax_t abs_n = n < 0 ? (static_cast<uintmax_t>(-(n + 1)) + 1U)
                            : static_cast<uintmax_t>(n);
    double base = static_cast<double>(static_cast<float>(x_abs.get_val()));
    double res = 1.0;
    if (abs_n & 4)
      res *= base;
    res *= res;
    if (abs_n & 2)
      res *= base;
    res *= res;
    if (abs_n & 1)
      res *= base;

    if (n < 0)
      res = 1.0 / res;

    return fputil::cast<bfloat16>(result_sign ? -res : res);
  }
  ///////// END - Check exceptional cases //////////////////////////////////////

  // Normalize subnormal bfloat16 inputs and extract exponent + 7-bit mantissa
  FPBits x_bits = x_abs;
  uint16_t x_u_log = x_bits.uintval();
  int m = x_bits.get_exponent();

  if ((x_u_log & FPBits::EXP_MASK) == 0U) {
    unsigned lz = cpp::countl_zero(static_cast<uint32_t>(x_u_log)) - 16;
    unsigned shift =
        lz - 8; // 1 sign + 8 exponent bits precede the 7-bit fraction
    x_bits.set_mantissa(static_cast<uint16_t>(x_u_log << shift));
    m = 1 - FPBits::EXP_BIAS - static_cast<int>(shift);
  }

  // bfloat16 has exactly 7 fraction bits, so mant directly indexes
  // RD[0..127] and LOG2_R[0..127]
  int f = static_cast<int>(x_bits.get_mantissa());

  x_bits.set_biased_exponent(FPBits::EXP_BIAS);
  double mant_d = static_cast<double>(static_cast<float>(x_bits.get_val()));
  double v = fputil::multiply_add(mant_d, RD[f], -1.0);

  constexpr double LOG2_COEFFS[5] = {
      0x1.71547652b8133p0, -0x1.71547652d1e33p-1, 0x1.ec70a098473dep-2,
      -0x1.7154c5ccdf121p-2, 0x1.2514fd90a130ap-2};
  double vsq = v * v;
  double lc0 = v * LOG2_COEFFS[0];
  double lc1 = fputil::multiply_add(v, LOG2_COEFFS[2], LOG2_COEFFS[1]);
  double lc2 = fputil::multiply_add(v, LOG2_COEFFS[4], LOG2_COEFFS[3]);
  double poly =
      fputil::multiply_add(vsq, fputil::multiply_add(vsq, lc2, lc1), lc0);
  double log2_x = static_cast<double>(m) + LOG2_R[f] + poly;
  double z = static_cast<double>(n) * log2_x;

  if (LIBC_UNLIKELY(z > 128.0)) // |x^n| >= 2^128 -> overflow
    return fputil::cast<bfloat16>(result_sign ? -0x1.0p130 : 0x1.0p130);
  if (LIBC_UNLIKELY(z < -135.0)) // |x^n| < 2^-135 -> underflow
    return fputil::cast<bfloat16>(result_sign ? -0x1.0p-140 : 0x1.0p-140);

  double result_d = exp2_range_reduced(z);
  return fputil::cast<bfloat16>(result_sign ? -result_d : result_d);
}

} // namespace math

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_POWNBF16_H
