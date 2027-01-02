//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Fast and small-table double-precision implementations of asin(x) with
/// < 1 ULP accuracy in FE_TONEAREST and < 2 ULP for all rounding modes.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_ASIN_DOUBLE_EVAL_FAST_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_ASIN_DOUBLE_EVAL_FAST_H

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/double_double.h"
#include "src/__support/FPUtil/fp_bitwise.h"
#include "src/__support/FPUtil/multiply_add.h"
#include "src/__support/FPUtil/sqrt.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/asin_double_utils.h"
#include "src/__support/math/asin_utils.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {

namespace asin_double_internal {
namespace fast {

// Lower bound for fast/small asin main range: 2^-26.
// For |x| < 2^-26:
//   |asin(x) - x| < |x|^3 / 5 < |x| * 2^-54 < ulp(x) / 2.
// Returning x stays within < 1 ULP and avoids subnormal underflow in x^2.
LIBC_INLINE_VAR constexpr uint64_t ASIN_FAST_MIN = 0x3e50'0000'0000'0000ULL;

// Handle inputs outside [ASIN_FAST_MIN, 1.0) (including +-0, subnormals, +-1,
// |x| > 1, +-Inf, and NaN) for fast/small asin.
LIBC_COLD LIBC_NOINLINE LIBC_INLINE double asin_fast_exceptional(double x) {
  FPBits x_bits(x);
  uint64_t x_abs = x_bits.abs().uintval();

  // |x| < ASIN_FAST_MIN (including +-0 and subnormals):
  if (x_abs < ASIN_FAST_MIN)
    return x;

  // |x| == 1.0: asin(+-1) ~ +-PI_OVER_2.hi (error < 0.5 ULP RN, < 1 ULP dir).
  if (x_abs == 0x3ff0'0000'0000'0000ULL)
    return x_bits.is_neg() ? -PI_OVER_2.hi : PI_OVER_2.hi;

  // NaN (check raw x_bits for NVPTX sNaN safety):
  if (x_bits.is_nan()) {
    if (x_bits.is_signaling_nan()) {
      fputil::raise_except_if_required(FE_INVALID);
      return FPBits::quiet_nan().get_val();
    }
    return x + x;
  }

  // |x| > 1.0 (finite or +-Inf): domain error.
  fputil::set_errno_if_required(EDOM);
  fputil::raise_except_if_required(FE_INVALID);
  return FPBits::quiet_nan().get_val();
}

// Core evaluation for double_eval_fast (SMALL == false, Estrin) and
// double_eval_small (SMALL == true, Horner loop) using ASINF_COEFFS (96 B) and
// a 1-NR rsqrt correction on 0.5 < |x| < 1.0.
// Provable error bounds across all inputs (FMA and non-FMA):
//   FE_TONEAREST:   < 1 ULP (<= 0.96 ULP Estrin, <= 0.90 ULP Horner)
//   Directed modes: < 2 ULP (<= 1.78 ULP Estrin, <= 1.66 ULP Horner)
template <bool SMALL> LIBC_ALWAYS_INLINE double asin_fast_impl(double x) {
  FPBits x_bits(x);
  uint64_t x_u = x_bits.uintval();
  uint64_t x_abs = x_u & ~FPBits::SIGN_MASK;
  constexpr uint64_t ONE_BITS = 0x3ff0'0000'0000'0000ULL;

  // Handle |x| < ASIN_FAST_MIN, |x| >= 1.0, +-0, subnormals, +-Inf, and NaN.
  if (LIBC_UNLIKELY((x_abs - ASIN_FAST_MIN) >= (ONE_BITS - ASIN_FAST_MIN)))
    return asin_fast_exceptional(x);

  auto eval_poly = [](double u) -> double {
    if constexpr (SMALL)
      return asin_internal::asin_eval_horner(u);
    else
      return asin_internal::asin_eval(u);
  };

  // Range 1: ASIN_FAST_MIN <= |x| <= 0.5.
  //   asin(x) ~ x + x^3 * P(x^2)
  if (x_abs <= 0x3fe0'0000'0000'0000ULL) {
    double xsq = x * x;
    double x3 = x * xsq;
    double p = eval_poly(xsq);
    return fputil::multiply_add(x3, p, x);
  }

  // Range 2: 0.5 < |x| < 1.0.
  //   u = (1 - |x|) / 2  (exact)
  //   2 * sqrt(u) ~ 2 * v + h * r_inv   (1-NR rsqrt, error < 2^-61 * sqrt(u))
  //   asin(x) ~ sign(x) * (pi/2 - (2 * v + 2 * v_lo) - 2 * v * u * P(u))
  double sign_d = FPBits(x_u & FPBits::SIGN_MASK).get_val();
  double ax = FPBits(x_abs).get_val();
  double half_ax = 0.5 * ax;
  double u = 0.5 - half_ax;

  double v = fputil::sqrt<double>(u);
  double r_inv = rsqrt_approx</*STEPS=*/1>(u);
  double p = eval_poly(u);
  double h = sqrt_residual(u, v);

  double neg2_v = -2.0 * v;
  double neg2_vl = -h * r_inv;
  // s.hi + s.lo = PI_OVER_2.hi - 2 * v
  DoubleDouble s = fputil::exact_add</*FAST2SUM=*/true>(PI_OVER_2.hi, neg2_v);
  double neg2_vu = neg2_v * u;
  double lo_base = (PI_OVER_2.lo + s.lo) + neg2_vl;
  // lo ~ PI_OVER_2.lo + s.lo - 2 * v_lo - 2 * v * u * P(u)
  double lo = fputil::multiply_add(neg2_vu, p, lo_base);
  double mag = s.hi + lo;
  return fputil::fp_xor(mag, sign_d);
}

} // namespace fast
} // namespace asin_double_internal

namespace double_eval_fast {

// Fast double-precision asin(x) using ASINF_COEFFS (96 B, Estrin) and 1-NR
// rsqrt on |x| > 0.5, with error < 1 ULP in FE_TONEAREST and < 2 ULP for all
// rounding modes.
LIBC_ALWAYS_INLINE double asin(double x) {
  return asin_double_internal::fast::asin_fast_impl</*SMALL=*/false>(x);
}

} // namespace double_eval_fast

namespace double_eval_small {

// Small-code-size double-precision asin(x) using ASINF_COEFFS (96 B, Horner
// loop) and 1-NR rsqrt on |x| > 0.5, with error < 1 ULP in FE_TONEAREST and
// < 2 ULP for all rounding modes.
LIBC_ALWAYS_INLINE double asin(double x) {
  return asin_double_internal::fast::asin_fast_impl</*SMALL=*/true>(x);
}

} // namespace double_eval_small

} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_ASIN_DOUBLE_EVAL_FAST_H
