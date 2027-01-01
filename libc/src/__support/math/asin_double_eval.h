//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Correctly rounded double-precision implementation of asin(x).
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_ASIN_DOUBLE_EVAL_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_ASIN_DOUBLE_EVAL_H

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/double_double.h"
#include "src/__support/FPUtil/except_value_utils.h"
#include "src/__support/FPUtil/fp_bitwise.h"
#include "src/__support/FPUtil/multiply_add.h"
#include "src/__support/FPUtil/sqrt.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/asin_accurate_128.h"
#include "src/__support/math/asin_double_utils.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {

namespace asin_double_internal {

// Largest |x| where 0 < |asin(x)| - |x| < ulp(x) / 2:
// For |x| in [2^-26, 2^-25), ulp(x) / 2 = 2^-79.
// Solving |asin(x)| - |x| = |x|^3 / 6 + 3|x|^5 / 40 + ... = 2^-79
// (near (6 * 2^-79)^(1/3)) gives:
//   |x| = 0x1.7137449123ef5fa...p-26.
// Rounded down to double: 0x1.7137449123ef5p-26.
LIBC_INLINE_VAR constexpr uint64_t ASIN_SMALL_BOUND = 0x3e57'1374'4912'3ef5ULL;

// Lower bound of the hot range: ASIN_SMALL_BOUND + 1 = 0x1.7137449123ef6p-26.
LIBC_INLINE_VAR constexpr uint64_t ASIN_HOT_MIN = ASIN_SMALL_BOUND + 1ULL;

// Handle inputs outside [ASIN_HOT_MIN, 1.0):
// - |x| <= ASIN_SMALL_BOUND (+-0, subnormals, and small normals)
// - |x| == 1.0 (+-pi/2)
// - NaN (signaling and quiet)
// - |x| > 1.0 (domain error, EDOM + FE_INVALID)
LIBC_COLD LIBC_NOINLINE LIBC_INLINE double asin_exceptional(double x) {
  FPBits x_bits(x);
  uint64_t x_abs = x_bits.abs().uintval();

  // |x| <= ASIN_SMALL_BOUND (including +-0 and subnormals):
  if (x_abs <= ASIN_SMALL_BOUND)
    return fputil::round_small_away_from_zero(x);

  // |x| == 1.0: asin(+-1) = +-pi/2.
  if (x_abs == 0x3ff0'0000'0000'0000ULL) {
    double pi_over_2_signed = x_bits.is_neg() ? -PI_OVER_2.hi : PI_OVER_2.hi;
    return fputil::round_result_slightly_away_from_zero(pi_over_2_signed);
  }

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

} // namespace asin_double_internal

namespace double_eval {

// Correctly rounded double-precision asin(x).
//
// We divide the domain into the following ranges:
// * |x| <= ASIN_SMALL_BOUND:
//     0 < |asin(x)| - |x| < ulp(x) / 2, so return x rounded slightly away from
//     zero.
// * ASIN_HOT_MIN <= |x| <= 0.5:
//     Perform range reduction on x^2 = x_sq.hi + x_sq.lo mod 2^-6 = 1/64:
//       k = idx * 2^-6,  idx in [0, 16]
//       t_hi = x_sq.hi - k  (exact by Sterbenz's Lemma for all rounding modes)
//       asin(x) = x * F_idx(t_hi + x_sq.lo)
// * 0.5 < |x| < 1.0:
//     Apply the double-angle identity:
//       u = (1 - |x|) / 2   (exact by Sterbenz's Lemma, u in (0, 0.25))
//       asin(x) = sign(x) * (pi/2 - 2 * sqrt(u) * F_idx(t))
//     where:
//       k = idx * 2^-6,  idx in [0, 16]
//       t = u - k        (exact for all rounding modes, |t| < 2^-7 + 2^-53)
//       2 * sqrt(u) ~ 2 * v + h / v
//     with v = sqrt(u) and h = u - v^2.
// * |x| >= 1.0 (or NaN):
//     Handled in asin_exceptional.
//
// Ziv rounding test error bound for all rounding modes (FMA and non-FMA):
//   total_err < 2^-64.1 * |z| < 2^-64 * |z|
// (supnorm < 2^-64.7, DoubleDouble c[0] + t * c[2] + Estrin tail < 2^-66.1,
// dropped zl * f.lo < 2^-68.9, non-FMA mul_dd / sqrt_residual < 2^-75).
// On Ziv failure (< 0.07%), fall back to asin_acos_accurate_128 (shared
// Frac128 engine).
LIBC_ALWAYS_INLINE double asin(double x) {
  using namespace asin_double_internal;

  FPBits x_bits(x);
  uint64_t x_u = x_bits.uintval();
  uint64_t x_abs = x_u & ~FPBits::SIGN_MASK;
  constexpr uint64_t ONE_BITS = 0x3ff0'0000'0000'0000ULL;

  // Handle |x| <= ASIN_SMALL_BOUND, |x| >= 1.0, +-0, subnormals, +-Inf, NaN.
  if (LIBC_UNLIKELY((x_abs - ASIN_HOT_MIN) >= (ONE_BITS - ASIN_HOT_MIN)))
    return asin_exceptional(x);

  // Main range 1: ASIN_HOT_MIN <= |x| <= 0.5.
  if (x_abs <= 0x3fe0'0000'0000'0000ULL) {
    // x_sq.hi + x_sq.lo ~ x^2 (exact on FMA; error < 2^-106 on non-FMA).
    DoubleDouble x_sq = fputil::mul_dd</*ACCURATE=*/true>(x, x);
    // Bias by 0.5 + 2^-7 - 2^-53 so x_sq.hi < 2^-7 always selects idx == 0
    // even in FE_UPWARD, making t_hi = x_sq.hi - k exact by Sterbenz's Lemma
    // for all rounding modes.
    double s = x_sq.hi + 0x1.03ffffffffffep-1;
    double k;
    unsigned idx = extract_idx_and_k(s, k);
    double t_hi = x_sq.hi - k;

    const double *c = ASIN_CR_COEFFS[idx];
    // f.hi + f.lo ~ F_idx(t_hi + x_sq.lo)
    DoubleDouble f = eval_asin_cr_poly</*HAS_T_LO=*/true>(t_hi, x_sq.lo, c);
    // prod.hi + prod.lo ~ x * f.hi
    DoubleDouble prod = fputil::mul_dd</*ACCURATE=*/false>(x, f.hi);

    double err = FPBits(x_abs).get_val() * 0x1.0p-64;
    double lo_l = prod.lo - err;
    double lo_u = prod.lo + err;
    double poly_l = fputil::multiply_add(x, f.lo, lo_l);
    double poly_u = fputil::multiply_add(x, f.lo, lo_u);
    double lower = prod.hi + poly_l;
    double upper = prod.hi + poly_u;
    if (LIBC_UNLIKELY(lower != upper))
      return asin_acos_accurate_128(x_abs, x_bits.sign(), /*is_acos=*/false);
    return upper;
  }

  // Main range 2: 0.5 < |x| < 1.0.
  uint64_t sign_u = x_u & FPBits::SIGN_MASK;
  double sign_d = FPBits(sign_u).get_val();
  double neg_sign_d = FPBits(sign_u ^ FPBits::SIGN_MASK).get_val();
  double ax = FPBits(x_abs).get_val();

  // u = (1 - |x|) / 2 (exact), s = u + 0.5 + 2^-7 = (1 + 2^-7) - 0.5 * |x|.
  double half_ax = 0.5 * ax;
  double u = 0.5 - half_ax;
  double s = 0x1.02p0 - half_ax;
  double k;
  unsigned idx = extract_idx_and_k(s, k);
  // t = u - k (exact for all rounding modes).
  double t = u - k;

  // z + zl ~ -sign(x) * 2 * sqrt(u) = -sign(x) * (2 * v + h / v).
  double v = fputil::sqrt<double>(u);
  double h = sqrt_residual(u, v);
  double vh_mag = 2.0 * v;
  double vl_mag = h / v;
  double z = fputil::fp_xor(vh_mag, neg_sign_d);
  double zl = fputil::fp_xor(vl_mag, neg_sign_d);
  double f0h = fputil::fp_xor(PI_OVER_2.hi, sign_d);
  double f0l = fputil::fp_xor(PI_OVER_2.lo, sign_d);

  const double *c = ASIN_CR_COEFFS[idx];
  // f.hi + f.lo ~ F_idx(t)
  DoubleDouble f = eval_asin_cr_poly</*HAS_T_LO=*/false>(t, 0.0, c);
  // prod.hi + prod.lo ~ z * f.hi
  DoubleDouble prod = fputil::mul_dd</*ACCURATE=*/false>(z, f.hi);
  // r.hi + r.lo = f0h + prod.hi (|f0h| = pi/2 > |prod.hi| <= 1.05)
  DoubleDouble r = fputil::exact_add</*FAST2SUM=*/true>(f0h, prod.hi);

  // lo_term ~ zl * f.hi + prod.lo (dropped |zl * f.lo| < 2^-68.9 * |z|)
  double lo_term = fputil::multiply_add(zl, f.hi, prod.lo);
  double lo_base = (f0l + r.lo) + lo_term;

  double err = vh_mag * 0x1.0p-64;
  double lo_l = lo_base - err;
  double lo_u = lo_base + err;
  double poly_l = fputil::multiply_add(z, f.lo, lo_l);
  double poly_u = fputil::multiply_add(z, f.lo, lo_u);
  double lower = r.hi + poly_l;
  double upper = r.hi + poly_u;
  if (LIBC_UNLIKELY(lower != upper))
    return asin_acos_accurate_128(x_abs, x_bits.sign(), /*is_acos=*/false);
  return upper;
}

} // namespace double_eval
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_ASIN_DOUBLE_EVAL_H
