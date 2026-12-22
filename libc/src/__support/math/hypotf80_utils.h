//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Shared 130-bit integer alignment and square-root helpers for hypotf80.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF80_UTILS_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF80_UTILS_H

#include "hdr/fenv_macros.h"
#include "src/__support/CPP/bit.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/float80.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/uint128.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace hypotf80_internal {

using fputil::Float80;

// Aligned 130-bit integer representation of a^2 + b^2 for hypotf80.
//
// Given S = s_hi * 2^128 + s_lo in [2^(2*root_msb), 2^(2*root_msb + 2)),
// computing
//   y = floor(sqrt(S))
//   rem = S - y^2
// directly yields the truncated significand, half-ULP round bit, and sticky
// state:
//   sig = y >> 1
//   round_bit = y & 1
//   rem_nonzero = sticky_bits || (rem != 0)
struct AlignedSum130 {
  // Upper 2 bits of S (in [0, 3]); s_hi * 2^128 + s_lo is exact up to
  // sticky_bits.
  uint64_t s_hi;
  // Lower 128 bits of S.
  UInt128 s_lo;
  // Target biased float80 exponent (0 when both inputs are subnormal; promoted
  // to 1 after sqrt if sig reaches 2^63).
  uint16_t out_exp;
  // Bit index of the leading 1 of floor(sqrt(S)), in [1, 64] (always 64 when
  // out_exp != 0).
  int root_msb;
  // True if non-zero bits of b_sig^2 were shifted out below bit 0 of S.
  bool sticky_bits;
  // True if carry out of 128 bits pushed out_exp to 0x7FFF (strict overflow in
  // all rounding modes; remaining fields are unused).
  bool overflow;
};

// Exact integer square root result:
//   root = floor(sqrt(S))
//   rem = S - root^2
struct ISqrtResult130 {
  UInt128 root;
  UInt128 rem;
};

// Encode a positive canonical float80 value from biased exponent out_exp in
// [0, 0x7FFF] and explicit 64-bit significand sig.
LIBC_ALWAYS_INLINE LIBC_CONSTEXPR_DEFAULT Float80 make_f80(uint16_t out_exp,
                                                           uint64_t sig) {
  using FPBits = fputil::FPBits<Float80>;
  using StorageType = typename FPBits::StorageType;
  StorageType bits =
      (static_cast<StorageType>(out_exp) << 64) | static_cast<StorageType>(sig);
  return FPBits(bits).get_val();
}

// Align finite non-zero inputs (a_exp, a_sig) and (b_exp, b_sig), with either
// a_exp >= b_exp, a_exp != 0, and a_exp - b_exp <= 32 (a_sig and b_sig need
// not be ordered when a_exp == b_exp != 0), or a_exp == b_exp == 0 with
// a_sig >= b_sig > 0, into a 130-bit integer sum:
//   S = s_hi * 2^128 + s_lo in [2^(2*root_msb), 2^(2*root_msb + 2))
// plus shifted-out sticky bit and target biased exponent out_exp.
//
// Exact magnitude relation:
//   - Normal output (out_exp >= 1, root_msb = 64):
//       sqrt(a^2 + b^2) = sqrt(S + eps) * 2^(out_exp - 16383 - 64)
//     where eps = 0 iff !sticky_bits and 0 < eps < 1 iff sticky_bits.
//   - Subnormal input pair (a_exp == b_exp == 0, out_exp == 0):
//       S = 4 * (a_sig^2 + b_sig^2)
//       sticky_bits = false
//       sqrt(a^2 + b^2) = sqrt(S) * 2^-16446.
LIBC_INLINE constexpr AlignedSum130
align_sum_u130(uint16_t a_exp, uint64_t a_sig, uint16_t b_exp, uint64_t b_sig) {
  UInt128 a_sq = static_cast<UInt128>(a_sig) * static_cast<UInt128>(a_sig);
  UInt128 b_sq = static_cast<UInt128>(b_sig) * static_cast<UInt128>(b_sig);

  if (LIBC_LIKELY(a_exp != 0)) {
    uint16_t b_exp_eff = (b_exp != 0) ? b_exp : static_cast<uint16_t>(1U);
    unsigned shift = static_cast<unsigned>(2U * (a_exp - b_exp_eff));
    UInt128 b_hi = (shift != 0) ? (b_sq >> shift) : b_sq;
    UInt128 b_lo = (shift != 0) ? (b_sq << (128U - shift)) : UInt128(0);
    UInt128 sum = a_sq + b_hi;
    if (sum < a_sq) {
      // Carry out of 128 bits: a^2 + b^2 >= 2^128 * 2^(2 * (a_exp - 16446)),
      // so sqrt(a^2 + b^2) > 2^(a_exp + 1 - 16383) (strictly overflows if
      // a_exp + 1 == 0x7FFF in all rounding modes).
      uint16_t out_exp = static_cast<uint16_t>(a_exp + 1U);
      if (LIBC_UNLIKELY(out_exp >= 0x7FFFU))
        return {0ULL, UInt128(0), out_exp, 64, true, true};
      return {1ULL, sum, out_exp, 64, b_lo != 0, false};
    }
    // Scale sum into [2^128, 2^130) by shifting left by 2 bits.
    uint64_t s_hi = static_cast<uint64_t>(sum >> 126);
    UInt128 s_lo = (sum << 2) | (b_lo >> 126);
    bool sticky_bits = (b_lo << 2) != 0;
    return {s_hi, s_lo, a_exp, 64, sticky_bits, false};
  }

  // Both inputs are subnormal: a_exp == b_exp == 0, 1 <= b_sig <= a_sig < 2^63.
  // With root_msb = 64 - countl_zero(a_sig), a_sig in [2^(root_msb - 1),
  // 2^root_msb), so S = 4 * (a_sq + b_sq) in [2^(2*root_msb),
  // 2^(2*root_msb+3)). Increment root_msb if S >= 2^(2*root_msb + 2).
  UInt128 sum = a_sq + b_sq;
  uint64_t s_hi = static_cast<uint64_t>(sum >> 126);
  UInt128 s_lo = sum << 2;
  int root_msb = 64 - cpp::countl_zero(a_sig);
  bool binade_carry = (root_msb == 63)
                          ? (s_hi != 0)
                          : (s_lo >= (UInt128(1) << (2 * root_msb + 2)));
  if (binade_carry)
    ++root_msb;
  return {s_hi, s_lo, 0U, root_msb, false, false};
}

// Extract the top 64 bits of S = s_hi * 2^128 + s_lo in
// [2^(2*root_msb), 2^(2*root_msb + 2)) normalized to [2^62, 2^64).
LIBC_INLINE constexpr uint64_t extract_top64_u130(uint64_t s_hi, UInt128 s_lo,
                                                  int root_msb) {
  if (root_msb == 64)
    return (s_hi << 62) | static_cast<uint64_t>(s_lo >> 66);
  if (root_msb >= 31)
    return static_cast<uint64_t>(s_lo >>
                                 static_cast<unsigned>(2 * root_msb - 62));
  return static_cast<uint64_t>(s_lo)
         << static_cast<unsigned>(62 - 2 * root_msb);
}

// Return floor((a * b) / 2^64).
LIBC_INLINE constexpr uint64_t mul_hi_u64(uint64_t a, uint64_t b) {
  return static_cast<uint64_t>((static_cast<UInt128>(a) * b) >> 64);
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

LIBC_NOINLINE LIBC_COLD LIBC_INLINE LIBC_CONSTEXPR_DEFAULT Float80
hypotf80_special(Float80 x, Float80 y) {
  using FPBits = fputil::FPBits<Float80>;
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

} // namespace hypotf80_internal
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF80_UTILS_H
