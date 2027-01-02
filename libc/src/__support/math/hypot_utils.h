//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Shared 108-bit integer alignment and square-root helpers for hypot.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_HYPOT_UTILS_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_HYPOT_UTILS_H

#include "hdr/fenv_macros.h"
#include "src/__support/CPP/bit.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/uint128.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace hypot_internal {

// Aligned 108-bit integer representation of a^2 + b^2 for double-precision
// hypot.
//
// Given sum in [2^(2*root_msb), 2^(2*root_msb + 2)), computing
//   y = floor(sqrt(sum))
//   rem = sum - y^2
// directly yields the truncated significand, half-ULP round bit, and sticky
// state:
//   sig = y >> 1
//   round_bit = y & 1
//   rem_nonzero = sticky_bits || (rem != 0)
struct AlignedSum108 {
  // Aligned 108-bit sum of squares (exact up to sticky_bits).
  UInt128 sum;
  // Target biased double exponent (0 when both inputs are subnormal;
  // promoted to 1 after sqrt if y reaches 2^53).
  uint16_t out_exp;
  // Bit index of the leading 1 of floor(sqrt(sum)), in [1, 53] (always 53 when
  // out_exp != 0).
  int root_msb;
  // True if non-zero bits of b_mant^2 or carry-shifted sum were shifted out.
  bool sticky_bits;
  // True if binade carry pushed out_exp to 0x7FF (strict overflow in all
  // rounding modes; remaining fields are unused).
  bool overflow;
};

// Exact integer square root result:
//   root = floor(sqrt(sum))
//   rem = sum - root^2
struct ISqrtResult108 {
  uint64_t root;
  uint64_t rem;
};

// Align finite ordered magnitudes a_abs >= b_abs > 0 (with a_exp - b_exp < 28
// or a_exp == 0) into an integer sum in [2^(2*root_msb), 2^(2*root_msb + 2))
// plus shifted-out sticky bit and target biased exponent out_exp.
//
// Exact magnitude relation:
//   - Normal output (out_exp >= 1, root_msb = 53):
//       sqrt(a^2 + b^2) = sqrt(sum + eps) * 2^(out_exp - 1023 - 53)
//     where eps = 0 iff !sticky_bits and 0 < eps < 1 iff sticky_bits.
//   - Subnormal input pair (a_exp == b_exp == 0, out_exp == 0):
//       sum = 4 * (a_frac^2 + b_frac^2)
//       sticky_bits = false
//       sqrt(a^2 + b^2) = sqrt(sum) * 2^-1075.
LIBC_INLINE constexpr AlignedSum108 align_sum_u108(uint64_t a_abs,
                                                   uint64_t b_abs) {
  constexpr uint64_t FRAC_MASK = (1ULL << 52) - 1ULL;
  constexpr uint64_t ONE = 1ULL << 53;

  uint16_t a_exp = static_cast<uint16_t>(a_abs >> 52);
  uint16_t b_exp = static_cast<uint16_t>(b_abs >> 52);
  uint16_t out_exp = a_exp;

  // Shift significands left by 1 bit to include the half-ULP rounding bit.
  uint64_t a_mant = (a_abs & FRAC_MASK) << 1;
  uint64_t b_mant = (b_abs & FRAC_MASK) << 1;

  int root_msb = 53;
  uint16_t a_exp_eff = a_exp;
  uint16_t b_exp_eff = b_exp;
  if (a_exp != 0) {
    a_mant |= ONE;
  } else {
    root_msb = 63 - cpp::countl_zero(a_mant);
    a_exp_eff = 1U;
  }
  if (b_exp != 0)
    b_mant |= ONE;
  else
    b_exp_eff = 1U;

  UInt128 a_sq = static_cast<UInt128>(a_mant) * static_cast<UInt128>(a_mant);
  UInt128 b_sq = static_cast<UInt128>(b_mant) * static_cast<UInt128>(b_mant);
  unsigned shift = static_cast<unsigned>(2U * (a_exp_eff - b_exp_eff));
  UInt128 b_shifted = b_sq >> shift;
  bool sticky_bits = (b_shifted << shift) != b_sq;
  UInt128 sum = a_sq + b_shifted;

  if (sum >= (UInt128(1) << static_cast<unsigned>(2 * root_msb + 2))) {
    if (LIBC_LIKELY(out_exp != 0)) {
      sticky_bits = sticky_bits || ((static_cast<uint64_t>(sum) & 3ULL) != 0);
      sum >>= 2;
      ++out_exp;
      if (LIBC_UNLIKELY(out_exp >= 0x7FFU))
        return {sum, out_exp, root_msb, sticky_bits, true};
    } else {
      ++root_msb;
    }
  }

  return {sum, out_exp, root_msb, sticky_bits, false};
}

// Extract top 32 bits of sum normalized to [2^30, 2^32) representing
//   x = sum * 2^(-2 * root_msb) in [1, 4)
// for 1 <= root_msb <= 53.
LIBC_INLINE constexpr uint32_t extract_top32_u108(UInt128 sum, int root_msb) {
  if (root_msb >= 15)
    return static_cast<uint32_t>(sum >>
                                 static_cast<unsigned>(2 * root_msb - 30));
  return static_cast<uint32_t>(sum) << static_cast<unsigned>(30 - 2 * root_msb);
}

// One Q1.31 Newton step for reciprocal square root r ~ 1 / sqrt(x):
//   x32 = floor(x * 2^30) in [2^30, 2^32)  (x in [1, 4))
//   r32 = r * 2^31 in [2^30, 2^31]         (|r * sqrt(x) - 1| <= E)
// Returns r_new * 2^31 with relative error bound:
//   |r_new * sqrt(x) - 1| <= (3 / 2) * E^2 + (1 / 2) * E^3
//                          + (1 + E) * ((1 + E)^2 / 4 + 5 / 2) * 2^-31.
LIBC_INLINE constexpr uint32_t rsqrt_q31_step(uint32_t x32, uint32_t r32) {
  // r_sq = floor(r^2 * 2^31)
  uint32_t r_sq =
      static_cast<uint32_t>((static_cast<uint64_t>(r32) * r32) >> 31);
  // t = floor(x_hat * r^2 * 2^31) in [2^30, 2^32)
  uint32_t t = static_cast<uint32_t>((static_cast<uint64_t>(x32) * r_sq) >> 30);
  // corr = floor(((3 - t * 2^-31) / 2) * 2^31) = 3 * 2^30 - 1 - floor((t-1)/2)
  uint32_t corr = 0xBFFF'FFFFU - ((t - 1U) >> 1);
  // r_new = floor(r * corr / 2^31) ~ r * ((3 - x * r^2) / 2) * 2^31
  return static_cast<uint32_t>((static_cast<uint64_t>(r32) * corr) >> 31);
}

// Integer reciprocal square root for x32 = floor(x * 2^30) in [2^30, 2^32),
// returning r32 ~ 2^31 / sqrt(x) without lookup tables.
// Relative error bounds (verified over all 2^17 quadratic seed endpoints):
//   - 2-interval quadratic seed on [1, 2) and [2, 4): |e0| < 2^-8.1
//   - After 2 Q1.31 Newton steps:                     |e2| < 4 * 2^-31 = 2^-29.
LIBC_INLINE constexpr uint32_t rsqrt_q31(uint32_t x32) {
  // Piecewise-quadratic seed in Q1.31 using the top 16 fraction bits:
  //   r ~ (c0 - c1 * t + c2 * t^2) * 2^16,  t = frac * 2^-16 in [0, 1).
  bool ge2 = (x32 >> 31) != 0;
  uint32_t frac = (x32 >> (ge2 ? 15U : 14U)) & 0xFFFFU;
  uint32_t c0 = ge2 ? 23087U : 32650U;
  uint32_t c1 = ge2 ? 10017U : 14166U;
  uint32_t c2 = ge2 ? 3359U : 4750U;
  uint32_t frac2 = (frac * frac) >> 16;
  uint32_t r = (c0 - ((c1 * frac) >> 16) + ((c2 * frac2) >> 16)) << 16;
  r = rsqrt_q31_step(x32, r);
  r = rsqrt_q31_step(x32, r);
  return r;
}

// Exact 108-bit integer square root for sum in
// [2^(2*root_msb), 2^(2*root_msb + 2)), 1 <= root_msb <= 53, initialized from:
//   x32 = extract_top32_u108(sum, root_msb)
//   r32 = r * 2^31,  |r * sqrt(x32 * 2^-30) - 1| <= 4 * 2^-31.
// Returns root = floor(sqrt(sum)) and rem = sum - root^2 using only
// 32 x 32 -> 64-bit multiplies and a signed 64-bit residual check.
//
// Error analysis:
//   Let:
//     s = sum * 2^(-2 * root_msb) in [1, 4)
//     x = x32 * 2^-30 in [1, 4 - 2^-30]
//   Then:
//     0 <= s - x < 2^-30
//     0 <= (sqrt(s) - sqrt(x)) / sqrt(s) < 2^-31
//   With y1_hat = floor(x32 * r32 / 2^32):
//     |y1_hat / (sqrt(s) * 2^29) - 1| < 4 * 2^-31 + 2^-31 + 2^-29 = 9 * 2^-31.
//   - For 1 <= root_msb <= 28:
//       y = y1_hat >> (29 - root_msb)
//       |y - floor(sqrt(sum))| <= 4
//       |sum - y^2| < 2^32 < 2^63.
//   - For 29 <= root_msb <= 53:
//       y1 = y1_hat * 2^(root_msb - 29)
//       y1^2 = y1_sq * 2^(2 * root_msb - 58)
//     Dividing both sum and y1^2 by 2^(root_msb - 2) gives:
//       s_mid = floor(sum / 2^(root_msb - 2)) mod 2^32
//       y_mid = floor(y1_sq / 2^(56 - root_msb)) mod 2^32
//       |d1_top| = |s_mid - y_mid| < 0.57 * 2^31 < 2^31  (fits in int32_t)
//       delta1 = (int64_t(d1_top) * r32) >> 34
//       |y1 + delta1 - sqrt(sum)| < 3 / 2
//       |y - floor(sqrt(sum))| <= 2
//       |sum - y^2| < 2^56 < 2^63  (exact in int64_t).
LIBC_INLINE constexpr ISqrtResult108
isqrt_u108_from_rsqrt(UInt128 sum, int root_msb, uint32_t x32, uint32_t r32) {
  // y1_hat ~ sqrt(s) * 2^29 in [2^29, 2^30)
  uint32_t y1_hat =
      static_cast<uint32_t>((static_cast<uint64_t>(x32) * r32) >> 32);
  uint64_t y = 0;
  if (root_msb <= 28) {
    y = y1_hat >> static_cast<unsigned>(29 - root_msb);
  } else {
    uint64_t y1 = static_cast<uint64_t>(y1_hat)
                  << static_cast<unsigned>(root_msb - 29);
    uint64_t y1_sq = static_cast<uint64_t>(y1_hat) * y1_hat;
    uint32_t s_mid =
        static_cast<uint32_t>(sum >> static_cast<unsigned>(root_msb - 2));
    uint32_t y_mid =
        static_cast<uint32_t>(y1_sq >> static_cast<unsigned>(56 - root_msb));
    int32_t d1_top = static_cast<int32_t>(s_mid - y_mid);
    // delta1 ~ (d1_top * 2^(root_msb - 2)) * (r32 / 2^31) / (2 * 2^root_msb)
    //        = (d1_top * r32) / 2^34
    int32_t delta1 =
        static_cast<int32_t>((static_cast<int64_t>(d1_top) * r32) >> 34);
    y = static_cast<uint64_t>(static_cast<int64_t>(y1) +
                              static_cast<int64_t>(delta1));
  }

  // Exact signed 64-bit residual adjustment (|y - floor(sqrt(sum))| <= 3).
  uint64_t sum_lo = static_cast<uint64_t>(sum);
  int64_t rem = static_cast<int64_t>(sum_lo - y * y);
  // (y - 1)^2 = y^2 - (2 * y - 1)
  while (rem < 0) {
    rem += static_cast<int64_t>((y << 1) - 1ULL);
    --y;
  }
  // (y + 1)^2 = y^2 + (2 * y + 1)
  while (rem >= static_cast<int64_t>((y << 1) + 1ULL)) {
    rem -= static_cast<int64_t>((y << 1) + 1ULL);
    ++y;
  }
  return {y, static_cast<uint64_t>(rem)};
}

LIBC_NOINLINE LIBC_COLD LIBC_INLINE LIBC_CONSTEXPR_DEFAULT double
hypot_special(double x, double y) {
  using FPBits = fputil::FPBits<double>;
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

} // namespace hypot_internal
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_HYPOT_UTILS_H
