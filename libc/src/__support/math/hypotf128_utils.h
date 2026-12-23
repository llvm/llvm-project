//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Shared 256-bit integer alignment and square-root helpers for hypotf128.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF128_UTILS_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF128_UTILS_H

#include "hdr/fenv_macros.h"
#include "src/__support/CPP/bit.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/float128.h"
#include "src/__support/big_int.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/uint128.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace hypotf128_internal {

using fputil::Float128;

// Aligned 256-bit integer representation of a^2 + b^2 for hypotf128.
//
// Given sum in [2^(2*root_msb), 2^(2*root_msb + 2)), computing
//   y = floor(sqrt(sum))
//   rem = sum - y^2
// directly yields the truncated significand, half-ULP round bit, and sticky
// state:
//   sig = y >> 1
//   round_bit = y & 1
//   rem_nonzero = sticky_bits || (rem != 0)
struct AlignedSum256 {
  // Aligned 256-bit sum of squares (exact up to sticky_bits).
  UInt<256> sum;
  // Target biased float128 exponent (0 when both inputs are subnormal;
  // promoted to 1 after sqrt if y reaches 2^113).
  uint64_t out_exp;
  // Bit index of the leading 1 of floor(sqrt(sum)), in [1, 113] (always 113
  // when out_exp != 0).
  int root_msb;
  // True if non-zero bits of b_mant^2 or carry-shifted sum were shifted out.
  bool sticky_bits;
  // True if binade carry pushed out_exp to 0x7FFF (strict overflow in all
  // rounding modes; remaining fields are unused).
  bool overflow;
};

// Exact integer square root result:
//   root = floor(sqrt(sum))
//   rem = sum - root^2
struct ISqrtResult256 {
  UInt128 root;
  UInt128 rem;
};

// Return floor((a * b) / 2^64).
LIBC_INLINE constexpr uint64_t mul_hi_u64(uint64_t a, uint64_t b) {
  return static_cast<uint64_t>(
      (static_cast<UInt128>(a) * static_cast<UInt128>(b)) >> 64);
}

// Align finite ordered magnitudes a_abs >= b_abs > 0 (with a_exp - b_exp < 57
// or a_exp == 0) into a 256-bit integer sum in
// [2^(2*root_msb), 2^(2*root_msb + 2)) plus shifted-out sticky bit and target
// biased exponent out_exp.
//
// Exact magnitude relation:
//   - Normal output (out_exp >= 1, root_msb = 113):
//       sqrt(a^2 + b^2) = sqrt(sum + eps) * 2^(out_exp - 16383 - 113)
//     where eps = 0 iff !sticky_bits and 0 < eps < 1 iff sticky_bits.
//   - Subnormal input pair (a_exp == b_exp == 0, out_exp == 0):
//       sum = 4 * (a_frac^2 + b_frac^2)
//       sticky_bits = false
//       sqrt(a^2 + b^2) = sqrt(sum) * 2^-16495.
LIBC_INLINE constexpr AlignedSum256 align_sum_u256(UInt128 a_abs,
                                                   UInt128 b_abs) {
  constexpr UInt128 FRAC_MASK = (UInt128(1) << 112) - 1;
  constexpr UInt128 ONE = UInt128(1) << 113;

  uint64_t a_exp = static_cast<uint64_t>(a_abs >> 112);
  uint64_t b_exp = static_cast<uint64_t>(b_abs >> 112);
  uint64_t out_exp = a_exp;

  // Shift significands left by 1 bit to include the half-ULP rounding bit.
  UInt128 a_mant = (a_abs & FRAC_MASK) << 1;
  UInt128 b_mant = (b_abs & FRAC_MASK) << 1;

  int root_msb = 113;
  uint64_t a_exp_eff = a_exp;
  uint64_t b_exp_eff = b_exp;
  if (a_exp != 0) {
    a_mant |= ONE;
  } else {
    root_msb = cpp::bit_width(a_mant) - 1;
    a_exp_eff = 1;
  }
  if (b_exp != 0) {
    b_mant |= ONE;
  } else {
    b_exp_eff = 1;
  }

  UInt<128> a_u128(a_mant);
  UInt<128> b_u128(b_mant);
  UInt<256> a_sq = a_u128.ful_mul(a_u128);
  UInt<256> b_sq = b_u128.ful_mul(b_u128);
  unsigned shift = static_cast<unsigned>(2ULL * (a_exp_eff - b_exp_eff));
  bool sticky_bits = b_sq.rshift_sticky(shift);
  UInt<256> sum = a_sq + b_sq;

  if (LIBC_LIKELY(out_exp != 0)) {
    // Check sum >= 2^(2 * 113 + 2) = 2^228.
    if (sum.extract_bits<uint64_t>(192) >= (1ULL << 36)) {
      bool carry_sticky = sum.rshift_sticky(2);
      sticky_bits = sticky_bits || carry_sticky;
      ++out_exp;
      if (LIBC_UNLIKELY(out_exp >= 0x7FFFULL))
        return {sum, out_exp, root_msb, sticky_bits, true};
    }
  } else {
    // Subnormal binade carry: check sum >= 2^(2 * root_msb + 2).
    if (cpp::bit_width(sum) > 2 * root_msb + 2)
      ++root_msb;
  }

  return {sum, out_exp, root_msb, sticky_bits, false};
}

// Extract top 64 bits of sum normalized to [2^62, 2^64) representing
//   s = sum * 2^(-2 * root_msb) in [1, 4)
// for 1 <= root_msb <= 113.
LIBC_INLINE constexpr uint64_t extract_top64_u256(const UInt<256> &sum,
                                                  int root_msb) {
  if (root_msb >= 31)
    return sum.extract_bits<uint64_t>(static_cast<unsigned>(2 * root_msb - 62));
  return static_cast<uint64_t>(sum) << static_cast<unsigned>(62 - 2 * root_msb);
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

// One Q1.63 Newton step for reciprocal square root r ~ 1 / sqrt(x):
//   s_top = x * 2^62 in [2^62, 2^64)  (x in [1, 4))
//   r32   = r * 2^31 in [2^30, 2^31]  (|r * sqrt(x) - 1| <= E)
// Returns r_new * 2^63 with relative error bound:
//   |r_new * sqrt(x) - 1| <= (3 / 2) * E^2 + (1 / 2) * E^3 + (1 + E) * 2^-60.
LIBC_INLINE constexpr uint64_t rsqrt_q63_step(uint64_t s_top, uint32_t r32) {
  // r64 = r * 2^63
  uint64_t r64 = static_cast<uint64_t>(r32) << 32;
  // r_sq = floor(r^2 * 2^62)
  uint64_t r_sq = mul_hi_u64(r64, r64);
  // t = floor(x * r^2 * 2^60)
  uint64_t t = mul_hi_u64(s_top, r_sq);
  // corr = ((3 - t * 2^-60) / 2) * 2^63
  uint64_t corr = ((3ULL << 60) - t) << 2;
  // r_new = floor(r * corr / 2^64) * 2 ~ r * ((3 - x * r^2) / 2) * 2^63
  return mul_hi_u64(r64, corr) << 1;
}

// Integer reciprocal square root for s_top = x * 2^62 in [2^62, 2^64),
// returning r64 ~ 2^63 / sqrt(x) without lookup tables.
// Relative error bounds (verified over all 2^17 quadratic seed endpoints):
//   - 2-interval quadratic seed on [1, 2) and [2, 4): |e0| < 2^-8.1
//   - After 2 Q1.31 Newton steps:                     |e2| < 4 * 2^-31 = 2^-29
//   - After 1 Q1.63 Newton step:                      |e3| < 2^-57.2.
LIBC_INLINE constexpr uint64_t rsqrt_q63(uint64_t s_top) {
  uint32_t x32 = static_cast<uint32_t>(s_top >> 32);
  bool ge2 = (s_top >> 63) != 0;
  uint32_t frac = static_cast<uint32_t>((s_top >> (ge2 ? 47U : 46U)) & 0xFFFFU);
  uint32_t c0 = ge2 ? 23087U : 32650U;
  uint32_t c1 = ge2 ? 10017U : 14166U;
  uint32_t c2 = ge2 ? 3359U : 4750U;
  // r ~ (c0 - c1 * t + c2 * t^2) * 2^16 in Q1.31, t = frac * 2^-16 in [0, 1)
  uint32_t frac2 = (frac * frac) >> 16;
  uint32_t r = (c0 - ((c1 * frac) >> 16) + ((c2 * frac2) >> 16)) << 16;
  r = rsqrt_q31_step(x32, r);
  r = rsqrt_q31_step(x32, r);
  return rsqrt_q63_step(s_top, r);
}

// Exact 256-bit integer square root for sum in
// [2^(2*root_msb), 2^(2*root_msb + 2)), 1 <= root_msb <= 113, initialized from:
//   s_top = extract_top64_u256(sum, root_msb)
//   r64 = r * 2^63,  |r * sqrt(s_top * 2^-62) - 1| <= 2^-57.2.
// Returns root = floor(sqrt(sum)) and rem = sum - root^2 without 256-bit
// squaring or 256-bit subtraction.
//
// Error analysis:
//   Let:
//     s = sum * 2^(-2 * root_msb) in [1, 4)
//     x = s_top * 2^-62 in [1, 4 - 2^-62]
//   Then:
//     0 <= s - x < 2^-62
//     0 <= (sqrt(s) - sqrt(x)) / sqrt(s) < 2^-63
//   With y1_hat = floor(s_top * r64 / 2^64):
//     |y1_hat / (sqrt(s) * 2^61) - 1| <= 2^-57.2 + 2^-63 + 2^-61 < 2^-57.
//   - For 1 <= root_msb <= 60:
//       y = y1_hat >> (61 - root_msb)
//       |y - floor(sqrt(sum))| <= 16
//       |sum - y^2| < 2^67 < 2^127.
//   - For 61 <= root_msb <= 113:
//       y1 = y1_hat * 2^(root_msb - 61)
//       y1^2 = y1_sq * 2^(2 * root_msb - 122)
//     Dividing both sum and y1^2 by 2^(root_msb - 2) gives:
//       s_mid = floor(sum / 2^(root_msb - 2)) mod 2^64
//       y_mid = floor(y1_sq / 2^(120 - root_msb)) mod 2^64
//       |d1_top| = |s_mid - y_mid| < 2^61 < 2^63  (fits in int64_t)
//       delta1 = (d1_top * r64) >> 66
//       |y1 + delta1 - sqrt(sum)| < 5 / 2
//       |y - floor(sqrt(sum))| <= 3
//       |sum - y^2| < 2^118 < 2^127  (exact in Int128).
LIBC_INLINE constexpr ISqrtResult256 isqrt_u256_from_rsqrt(const UInt<256> &sum,
                                                           int root_msb,
                                                           uint64_t s_top,
                                                           uint64_t r64) {
  // y1_hat ~ sqrt(s) * 2^61 in [2^61, 2^62)
  uint64_t y1_hat = mul_hi_u64(s_top, r64);
  UInt128 y{};
  if (root_msb <= 60) {
    y = static_cast<UInt128>(y1_hat >> static_cast<unsigned>(61 - root_msb));
  } else {
    UInt128 y1 = static_cast<UInt128>(y1_hat)
                 << static_cast<unsigned>(root_msb - 61);
    UInt128 y1_sq = static_cast<UInt128>(y1_hat) * static_cast<UInt128>(y1_hat);
    uint64_t s_mid =
        sum.extract_bits<uint64_t>(static_cast<unsigned>(root_msb - 2));
    uint64_t y_mid =
        static_cast<uint64_t>(y1_sq >> static_cast<unsigned>(120 - root_msb));
    int64_t d1_top = static_cast<int64_t>(s_mid - y_mid);
    // delta1 ~ (d1_top * 2^(root_msb - 2)) * (r64 / 2^63) / (2 * 2^root_msb)
    //        = (d1_top * r64) / 2^66
    int64_t delta1 = static_cast<int64_t>(
        (static_cast<Int128>(d1_top) * static_cast<Int128>(r64)) >> 66);
    y = static_cast<UInt128>(static_cast<Int128>(y1) +
                             static_cast<Int128>(delta1));
  }

  UInt128 sum_lo = static_cast<UInt128>(sum);
  Int128 rem = static_cast<Int128>(sum_lo - y * y);
  while (rem < 0) {
    rem += static_cast<Int128>((y << 1) - 1);
    --y;
  }
  while (rem >= static_cast<Int128>((y << 1) + 1)) {
    rem -= static_cast<Int128>((y << 1) + 1);
    ++y;
  }
  return {y, static_cast<UInt128>(rem)};
}

LIBC_NOINLINE LIBC_COLD LIBC_INLINE LIBC_CONSTEXPR_DEFAULT Float128
hypotf128_special(Float128 x, Float128 y) {
  using FPBits = fputil::FPBits<Float128>;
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

} // namespace hypotf128_internal
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF128_UTILS_H
