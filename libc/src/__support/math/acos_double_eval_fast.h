//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Fast and small-table double-precision implementations of acos(x) with
/// < 1 ULP accuracy in FE_TONEAREST and < 2 ULP for all rounding modes.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_ACOS_DOUBLE_EVAL_FAST_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_ACOS_DOUBLE_EVAL_FAST_H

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

// Lower bound for fast/small acos main range: 2^-54.
// For |x| < 2^-54:
//   |acos(x) - PI_OVER_2.hi| < 2^-54 + PI_OVER_2.lo < 0.53 * ulp(pi/2).
// Returning PI_OVER_2.hi stays within < 1 ULP in FE_TONEAREST and < 2 ULP in
// directed rounding modes, and keeps x^3 >= 2^-162 normal on the main path.
LIBC_INLINE_VAR constexpr uint64_t ACOS_FAST_MIN = 0x3c90'0000'0000'0000ULL;

// Handle inputs outside [ACOS_FAST_MIN, 1.0) (including +-0, subnormals, +-1,
// |x| > 1, +-Inf, and NaN) for fast/small acos.
LIBC_COLD LIBC_NOINLINE LIBC_INLINE double acos_fast_exceptional(double x) {
  FPBits x_bits(x);
  uint64_t x_abs = x_bits.abs().uintval();

  // |x| < ACOS_FAST_MIN (including +-0 and subnormals):
  if (x_abs < ACOS_FAST_MIN)
    return PI_OVER_2.hi;

  // |x| == 1.0: acos(1) = +0.0, acos(-1) ~ PI.hi.
  if (x_abs == 0x3ff0'0000'0000'0000ULL)
    return x_bits.is_neg() ? PI.hi : 0.0;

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
template <bool SMALL> LIBC_ALWAYS_INLINE double acos_fast_impl(double x) {
  FPBits x_bits(x);
  uint64_t x_u = x_bits.uintval();
  uint64_t x_abs = x_u & ~FPBits::SIGN_MASK;
  constexpr uint64_t ONE_BITS = 0x3ff0'0000'0000'0000ULL;

  // Handle |x| < ACOS_FAST_MIN, |x| >= 1.0, +-0, subnormals, +-Inf, and NaN.
  if (LIBC_UNLIKELY((x_abs - ACOS_FAST_MIN) >= (ONE_BITS - ACOS_FAST_MIN)))
    return acos_fast_exceptional(x);

  auto eval_poly = [](double u) -> double {
    if constexpr (SMALL)
      return asin_internal::asin_eval_horner(u);
    else
      return asin_internal::asin_eval(u);
  };

  // Range 1: ACOS_FAST_MIN <= |x| <= 0.5.
  //   acos(x) ~ pi/2 - x - x^3 * P(x^2)
  if (x_abs <= 0x3fe0'0000'0000'0000ULL) {
    double xsq = x * x;
    double x3 = x * xsq;
    double p = eval_poly(xsq);
    // s.hi + s.lo = PI_OVER_2.hi - x
    DoubleDouble s = fputil::exact_add</*FAST2SUM=*/true>(PI_OVER_2.hi, -x);
    double lo_base = PI_OVER_2.lo + s.lo;
    // lo ~ PI_OVER_2.lo + s.lo - x^3 * P(x^2)
    double lo = fputil::sub_multiply(lo_base, x3, p);
    return s.hi + lo;
  }

  // Range 2: 0.5 < |x| < 1.0.
  //   u = (1 - |x|) / 2  (exact)
  //   z + zl ~ sign(x) * (2 * v + h * r_inv)   (1-NR rsqrt)
  //   acos(x) ~ base + (z + zl) + z * u * P(u),  base = {0, pi}[x < 0]
  uint64_t sign_bit = x_u >> 63;
  double sign_d = FPBits(x_u & FPBits::SIGN_MASK).get_val();
  double ax = FPBits(x_abs).get_val();
  double half_ax = 0.5 * ax;
  double u = 0.5 - half_ax;

  double v = fputil::sqrt<double>(u);
  double r_inv = rsqrt_approx</*STEPS=*/1>(u);
  double p = eval_poly(u);
  double h = sqrt_residual(u, v);

  double vh_mag = 2.0 * v;
  double vl_mag = h * r_inv;
  double z = fputil::fp_xor(vh_mag, sign_d);
  double zl = fputil::fp_xor(vl_mag, sign_d);
  DoubleDouble base = ACOS_LARGE_BASE[sign_bit];

  // s.hi + s.lo = base.hi + z (exact when base.hi == 0 or base.hi == pi)
  DoubleDouble s = fputil::exact_add</*FAST2SUM=*/true>(base.hi, z);
  double zu = z * u;
  double lo_base = (base.lo + s.lo) + zl;
  // lo ~ base.lo + s.lo + zl + z * u * P(u)
  double lo = fputil::multiply_add(zu, p, lo_base);
  return s.hi + lo;
}

} // namespace fast
} // namespace asin_double_internal

namespace double_eval_fast {

// Fast double-precision acos(x) using ASINF_COEFFS (96 B, Estrin) and 1-NR
// rsqrt on |x| > 0.5, with error < 1 ULP in FE_TONEAREST and < 2 ULP for all
// rounding modes.
LIBC_ALWAYS_INLINE double acos(double x) {
  return asin_double_internal::fast::acos_fast_impl</*SMALL=*/false>(x);
}

} // namespace double_eval_fast

namespace double_eval_small {

// Small-code-size double-precision acos(x) using ASINF_COEFFS (96 B, Horner
// loop) and 1-NR rsqrt on |x| > 0.5, with error < 1 ULP in FE_TONEAREST and
// < 2 ULP for all rounding modes.
LIBC_ALWAYS_INLINE double acos(double x) {
  return asin_double_internal::fast::acos_fast_impl</*SMALL=*/true>(x);
}

} // namespace double_eval_small

} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_ACOS_DOUBLE_EVAL_FAST_H
