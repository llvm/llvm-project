//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Hardware double-precision implementation of hypotf.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF_DOUBLE_EVAL_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF_DOUBLE_EVAL_H

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/cast.h"
#include "src/__support/FPUtil/except_value_utils.h"
#include "src/__support/FPUtil/sqrt.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace double_eval {

namespace hypotf_double_internal {

// Convert double-precision sqrt(x^2 + y^2) to float, setting errno = ERANGE on
// overflow for all four IEEE 754 rounding modes.
LIBC_INLINE float cast_hypotf_result(double r) {
  if (LIBC_UNLIKELY(r > 0x1.fffffep+127)) {
    if (r >= 0x1.0p+128)
      return fputil::set_overflow<float>();
    float res = fputil::cast<float>(r);
    if (fputil::FPBits<float>(res).is_inf())
      fputil::set_errno_if_required(ERANGE);
    return res;
  }
  return fputil::cast<float>(r);
}

// Resolve hard-to-round cases where r = sqrt(sum_sq) lands exactly on a
// 25-bit float value or midpoint ((r_u & 0x0FFF'FFFFU) == 0).
// Since r has at most 25 significant bits, r^2 is exact in 50 bits of double
// for all four rounding modes without FMA, and (sum_sq - r^2) + sum_sq_lo has
// the exact sign of (x^2 + y^2) - r^2.
LIBC_NOINLINE LIBC_COLD LIBC_INLINE float
hypotf_hard_to_round(uint32_t x_a, uint32_t y_a, double r) {
  using DoubleBits = fputil::FPBits<double>;
  using FPBits = fputil::FPBits<float>;

  bool y_a_smaller = y_a < x_a;
  double a_d = static_cast<double>(FPBits(y_a_smaller ? x_a : y_a).get_val());
  double b_d = static_cast<double>(FPBits(y_a_smaller ? y_a : x_a).get_val());
  double a = a_d * a_d;
  double b = b_d * b_d;
  double sum_sq = a + b;

  // Recover the exact sign of (a + b) - r^2 using FastTwoSum for sum_sq_lo.
  // For exact Pythagorean triples (a + b == r^2), all operations are exact
  // (err == 0.0) and r_u is unchanged with no spurious exceptions.
  double diff_a = sum_sq - a;
  double sum_sq_lo = b - diff_a;
  double r_sq = r * r;
  double rem_hi = sum_sq - r_sq;
  double err = rem_hi + sum_sq_lo;

  uint64_t r_u = DoubleBits(r).uintval();
  if (err > 0.0)
    r_u |= 1ULL;
  else if (err < 0.0)
    r_u -= 1ULL;

  return cast_hypotf_result(DoubleBits(r_u).get_val());
}

// Handle special inputs (Inf/NaN) and large finite inputs with
// max(|x|, |y|) >= 2^127 where sqrt(x^2 + y^2) can overflow float.
LIBC_NOINLINE LIBC_COLD LIBC_INLINE float
hypotf_large_or_special(float x, float y, uint32_t x_a, uint32_t y_a) {
  using DoubleBits = fputil::FPBits<double>;
  using FPBits = fputil::FPBits<float>;

  if (x_a >= FPBits::EXP_MASK || y_a >= FPBits::EXP_MASK) {
    FPBits x_bits(x);
    FPBits y_bits(y);
    if (x_bits.is_signaling_nan() || y_bits.is_signaling_nan()) {
      fputil::raise_except_if_required(FE_INVALID);
      return FPBits::quiet_nan().get_val();
    }
    if (x_bits.is_inf() || y_bits.is_inf())
      return FPBits::inf().get_val();
    return x_bits.is_nan() ? x : y;
  }

  double xd = static_cast<double>(x);
  double yd = static_cast<double>(y);
  double x_sq = xd * xd;
  double y_sq = yd * yd;
  double sum_sq = x_sq + y_sq;

  DoubleBits result(fputil::sqrt<double>(sum_sq));
  double r = result.get_val();
  uint64_t r_u = result.uintval();
  if (LIBC_UNLIKELY((static_cast<uint32_t>(r_u) & 0x0FFF'FFFFU) == 0U))
    return hypotf_hard_to_round(x_a, y_a, r);

  return cast_hypotf_result(r);
}

} // namespace hypotf_double_internal

LIBC_ALWAYS_INLINE float hypotf(float x, float y) {
  using DoubleBits = fputil::FPBits<double>;
  using FPBits = fputil::FPBits<float>;

  constexpr uint32_t LARGE_BOUND = 0x7F00'0000U; // 2^127

  uint32_t x_a = FPBits(x).uintval() & 0x7FFF'FFFFU;
  uint32_t y_a = FPBits(y).uintval() & 0x7FFF'FFFFU;
  uint32_t max_a = (x_a > y_a) ? x_a : y_a;

  // When max(|x|, |y|) < 2^127, both inputs are finite and
  //   sqrt(x^2 + y^2) < sqrt(2) * 2^127 < 0x1.fffffep+127,
  // so float overflow is impossible on the fast path.
  if (LIBC_UNLIKELY(max_a >= LARGE_BOUND))
    return hypotf_double_internal::hypotf_large_or_special(x, y, x_a, y_a);

  double xd = static_cast<double>(x);
  double yd = static_cast<double>(y);

  // x^2 and y^2 are exact in 48 bits of double precision.
  double x_sq = xd * xd;
  double y_sq = yd * yd;
  double sum_sq = x_sq + y_sq;

  DoubleBits result(fputil::sqrt<double>(sum_sq));
  double r = result.get_val();

  // Every float value and midpoint B (normal or subnormal) has <= 25
  // significant bits, so both B and B^2 (<= 50 bits) are exact in double.
  // Monotonic sum_sq and sqrt therefore never strictly cross B in any rounding
  // mode; only r == B ((r_u32 & 0x0FFF'FFFFU) == 0) requires correction.
  uint64_t r_u = result.uintval();
  uint32_t r_u32 = static_cast<uint32_t>(r_u);
  if (LIBC_UNLIKELY((r_u32 & 0x0FFF'FFFFU) == 0U))
    return hypotf_double_internal::hypotf_hard_to_round(x_a, y_a, r);

  return fputil::cast<float>(r);
}

} // namespace double_eval
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF_DOUBLE_EVAL_H
