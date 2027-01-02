//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Hardware single-precision implementation of hypotf128.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF128_FLOAT_EVAL_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF128_FLOAT_EVAL_H

#include "src/__support/CPP/bit.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/except_value_utils.h"
#include "src/__support/FPUtil/float128.h"
#include "src/__support/FPUtil/sqrt.h"
#include "src/__support/big_int.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/hypotf128_utils.h"
#include "src/__support/uint128.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace float_eval {

namespace hypotf128_float_internal {

// Exact integer square root for sum in
// [2^(2*root_msb), 2^(2*root_msb + 2)), 1 <= root_msb <= 113, initialized from
// hardware float sqrt.
// Returns root = floor(sqrt(sum)) and rem = sum - root^2 without double
// operations, lookup tables, or float-to-integer conversions.
//
// Error analysis for all four IEEE 754 rounding modes:
//   Let:
//     s_top = extract_top64_u256(sum, root_msb) in [2^62, 2^64)
//     x = s_top * 2^-62 in [1, 4)
//     s_f = trunc24(x) in [1, 4 - 2^-22]
//   Then 0 <= (x - s_f) / x < 2^-23, so for all four rounding modes:
//     r_f = sqrt(s_f) in [1.0f, 2.0f]
//     s_inv_f = 1.0f / s_f in [0.25f, 1.0f]  (issued in parallel with sqrt)
//     r_inv_f = r_f * s_inv_f in [0.5f - 2^-25, 1.0f + 2^-23]
//     |r_inv_f * sqrt(x) - 1| < 6 * 2^-24.
//   Bit-extracting r_inv_f into Q1.31 gives exact r32 = r_inv_f * 2^31 in
//   [2^30 - 64, 2^31 + 256] (biased exp in {125, 126, 127}):
//   - After 1 Q1.31 Newton step on x32 = s_top >> 32:
//       |r1 * sqrt(x) - 1| < 3.5 * 2^-31
//   - After 1 Q1.63 Newton step:
//       |r64 * 2^-63 * sqrt(x) - 1| < 2^-57.2.
//   Passing r64 to isqrt_u256_from_rsqrt recovers the exact root.
LIBC_INLINE hypotf128_internal::ISqrtResult256 isqrt_u256(const UInt<256> &sum,
                                                          int root_msb) {
  uint64_t s_top = hypotf128_internal::extract_top64_u256(sum, root_msb);

  // Extract top 24 bits of s_top into normal float s_f in [1, 4 - 2^-22].
  bool ge2 = (s_top >> 63) != 0;
  uint32_t s_exp = (127U + (ge2 ? 1U : 0U)) << 23;
  uint32_t s_mant =
      static_cast<uint32_t>(s_top >> (ge2 ? 40U : 39U)) & 0x7F'FFFFU;
  float s_f = cpp::bit_cast<float>(s_exp | s_mant);
  float r_f = fputil::sqrt<float>(s_f);
  float s_inv_f = 1.0f / s_f;
  float r_inv_f = r_f * s_inv_f;

  // Bit-extract r32 = r_inv_f * 2^31 (biased exp in {125, 126, 127}).
  uint32_t ri_bits = cpp::bit_cast<uint32_t>(r_inv_f);
  uint32_t ri_mant = (1U << 23) | (ri_bits & 0x7F'FFFFU);
  uint32_t r32 = ri_mant << ((ri_bits >> 23) - 119U);

  // Refine seed to relative error < 2^-57.2 via 1 Q1.31 + 1 Q1.63 Newton step.
  uint32_t x32 = static_cast<uint32_t>(s_top >> 32);
  r32 = hypotf128_internal::rsqrt_q31_step(x32, r32);
  uint64_t r64 = hypotf128_internal::rsqrt_q63_step(s_top, r32);

  return hypotf128_internal::isqrt_u256_from_rsqrt(sum, root_msb, s_top, r64);
}

} // namespace hypotf128_float_internal

// Correctly rounded hypotf128(x, y) = sqrt(x^2 + y^2) for targets with hardware
// float sqrt and no double sqrt, using exact 256-bit alignment, Q1.31 and Q1.63
// Newton steps initialized from float sqrt, and float rounding without querying
// the rounding mode.
LIBC_ALWAYS_INLINE fputil::Float128 hypotf128(fputil::Float128 x,
                                              fputil::Float128 y) {
  using fputil::Float128;
  using FPBits = fputil::FPBits<Float128>;

  constexpr UInt128 SIGN_MASK = UInt128(1) << 127;
  constexpr UInt128 EXP_INF = UInt128(0x7FFFULL) << 112;
  constexpr UInt128 FRAC_MASK = (UInt128(1) << 112) - 1;
  constexpr UInt128 ONE = UInt128(1) << 113;

  UInt128 x_abs = FPBits(x).uintval() & ~SIGN_MASK;
  UInt128 y_abs = FPBits(y).uintval() & ~SIGN_MASK;

  bool x_larger = x_abs >= y_abs;
  UInt128 a_abs = x_larger ? x_abs : y_abs;
  UInt128 b_abs = x_larger ? y_abs : x_abs;

  if (LIBC_UNLIKELY(a_abs >= EXP_INF))
    return hypotf128_internal::hypotf128_special(x, y);

  if (LIBC_UNLIKELY(b_abs == 0))
    return FPBits(a_abs).get_val();

  uint64_t a_exp = static_cast<uint64_t>(a_abs >> 112);
  uint64_t b_exp = static_cast<uint64_t>(b_abs >> 112);

  // When a is normal and a_exp - b_exp >= 57 (including subnormal b when
  // a_exp >= 57):
  //   0 < sqrt(a^2 + b^2) - |a| < b^2 / (2 * |a|) < ulp(a) / 2.
  if (LIBC_UNLIKELY(a_exp != 0 && (a_exp - b_exp) >= 57))
    return fputil::round_from_bits<Float128, float>(
        static_cast<uint32_t>(a_exp), a_abs & FRAC_MASK, false, true);

  hypotf128_internal::AlignedSum256 aligned =
      hypotf128_internal::align_sum_u256(a_abs, b_abs);
  if (LIBC_UNLIKELY(aligned.overflow))
    return fputil::set_overflow<Float128, float>();

  auto [y_root, rem] =
      hypotf128_float_internal::isqrt_u256(aligned.sum, aligned.root_msb);

  bool round_bit = (static_cast<uint64_t>(y_root) & 1ULL) != 0;
  bool rem_nonzero = aligned.sticky_bits || (rem != 0);
  uint64_t out_exp = aligned.out_exp;

  if (y_root >= ONE) {
    y_root -= ONE;
    if (out_exp == 0)
      out_exp = 1;
  }

#ifndef LIBC_MATH_HAS_NO_EXCEPT
  if (LIBC_UNLIKELY(out_exp == 0 && (round_bit || rem_nonzero))) {
    bool underflow = true;
    // IEEE 754 after-rounding tininess at min_normal = 2^-16382 = 2^113 *
    // 2^-16495:
    // - If y_root <= 2^113 - 2, unbounded 113-bit rounding stays < min_normal.
    // - If y_root == 2^113 - 1, sum = 4 * (a_frac^2 + b_frac^2) = 0 (mod 4)
    //   while (2^113 - 1)^2 = 1 (mod 4), so sqrt(sum) crosses the midpoint
    //   2^113 - 1/2 iff rem >= 2^113. Adding 0.75f or 0.25f to 2^24 - 1
    //   carries to 2^24 in the exact rounding modes where unbounded rounding
    //   reaches min_normal.
    if constexpr (fputil::UNDERFLOW_AFTER_ROUNDING) {
      if (y_root == (ONE - 1)) {
        bool above_mid = (rem >> 113) != 0;
#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
        underflow = !above_mid;
#else
        constexpr float MAX_UNB = 0x1.fffffep+23f;
        float tail_unb = above_mid ? 0.75f : 0.25f;
        LIBC_DO_NOT_OPTIMIZE_ROUNDING(tail_unb);
        underflow = (MAX_UNB + tail_unb) < 0x1.0p+24f;
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
      }
    }
    if (underflow)
      fputil::raise_underflow_except_if_required<float>();
  }
#endif // !LIBC_MATH_HAS_NO_EXCEPT

  return fputil::round_from_bits<Float128, float>(
      static_cast<uint32_t>(out_exp), y_root >> 1, round_bit, rem_nonzero);
}

} // namespace float_eval
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF128_FLOAT_EVAL_H
