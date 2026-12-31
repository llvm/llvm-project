//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// 128-bit fixed-point accurate pass for double-precision asin(x) and acos(x),
/// sharing atan_accurate_128.h lookup tables and polynomial evaluation.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_ASIN_ACCURATE_128_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_ASIN_ACCURATE_128_H

#include "src/__support/CPP/bit.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/sqrt.h"
#include "src/__support/big_int.h"
#include "src/__support/common.h"
#include "src/__support/frac128.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/math/atan_accurate_128.h"
#include "src/__support/sign.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace asin_double_internal {

// Compute sqrt(c2_norm) in Frac128 (bit 127 = 2^-1, value in [1/2, 1)) for
// c2_norm in [1/4, 1) (bit 126 or bit 127 set):
//   double sqrt seed (~53 bits)
//   -> 64-bit residual step (~63 bits)
//   -> 128-bit residual step (~125 bits).
// Error bound for all rounding modes:
//   |s_norm - sqrt(c2_norm)| < 2^-125.
LIBC_COLD LIBC_INLINE Frac128 frac128_sqrt_norm(const UInt<128> &c2_norm) {
  // Double seed in [0.5, 1.0]; bit-extract s0 directly instead of casting
  // s0_d * 2^63 to int64_t so compilers cannot speculate cvttsd2si on 2^63
  // and raise a spurious FE_INVALID when s0_d == 1.0.
  double c2_d = static_cast<double>(c2_norm.val[1]) * 0x1.0p-64;
  double s0_d = fputil::sqrt<double>(c2_d);
  uint64_t s0_bits = cpp::bit_cast<uint64_t>(s0_d);
  uint64_t s0 = (s0_bits >= 0x3ff0'0000'0000'0000ULL)
                    ? ~0ULL
                    : (((s0_bits & fputil::FPBits<double>::FRACTION_MASK) |
                        (1ULL << fputil::FPBits<double>::FRACTION_LEN))
                       << 11);

  // r0 ~ 1 / (2 * s0) in [1/2, 1) (lsb = 2^-64), refined to ~62 bits.
  int64_t s0_hi63 = static_cast<int64_t>(s0 >> 1);
  uint64_t r0 = static_cast<uint64_t>(static_cast<int64_t>(
                    0x1.ffffffffffff8p124 / static_cast<double>(s0_hi63)))
                << 1;
  uint64_t prod0 = (UInt<128>(s0) * UInt<128>(r0)).val[1];
  uint64_t err_r0 = (1ULL << 63) - prod0 - 2;
  r0 += (UInt<128>(r0) * UInt<128>(err_r0)).val[1] << 1;

  // Step 1: exact 128-bit residual h0 = c2_norm - s0^2 (|h0| < 2^-51).
  UInt<128> s0_sq = UInt<128>(s0) * UInt<128>(s0);
  bool neg0 = c2_norm < s0_sq;
  UInt<128> abs_h0 = neg0 ? (s0_sq - c2_norm) : (c2_norm - s0_sq);
  // Shift left by 48 (no overflow since |h0| < 2^-51) so top word has
  // lsb = 2^-112; high word of (abs_h0_sh.hi * r0) >> 48 has lsb = 2^-64.
  UInt<128> abs_h0_sh = abs_h0 << 48;
  uint64_t corr0 = (UInt<128>(abs_h0_sh.val[1]) * UInt<128>(r0)).val[1] >> 48;
  // Clamp s1 to ~0ULL (sqrt(c2) < 1 strictly for c2_norm < 2^128).
  uint64_t s1 =
      neg0 ? (s0 - corr0) : ((corr0 > ~0ULL - s0) ? ~0ULL : (s0 + corr0));

  // Refine r1 ~ 1 / (2 * s1) to ~62 bits via one signed 64-bit NR step.
  uint64_t prod1 = (UInt<128>(s1) * UInt<128>(r0)).val[1];
  int64_t err_r1 = static_cast<int64_t>((1ULL << 63) - prod1);
  uint64_t abs_err_r1 = static_cast<uint64_t>(err_r1 < 0 ? -err_r1 : err_r1);
  uint64_t dr1 = (UInt<128>(r0) * UInt<128>(abs_err_r1)).val[1] << 1;
  uint64_t r1 = (err_r1 < 0) ? (r0 - dr1) : (r0 + dr1);

  // Step 2: exact 128-bit residual h1 = c2_norm - s1^2, and
  //   corr1 = (abs_h1 * r1) >> 64 ~ |h1| / (2 * s1) (lsb = 2^-128).
  UInt<128> s1_sq = UInt<128>(s1) * UInt<128>(s1);
  bool neg1 = c2_norm < s1_sq;
  UInt<128> abs_h1 = neg1 ? (s1_sq - c2_norm) : (c2_norm - s1_sq);
  UInt<128> hi_part = UInt<128>(abs_h1.val[1]) * UInt<128>(r1);
  uint64_t lo_part = (UInt<128>(abs_h1.val[0]) * UInt<128>(r1)).val[1];
  UInt<128> corr1 = hi_part + UInt<128>(lo_part);

  // res ~ sqrt(c2_norm) (lsb = 2^-128); fold Step 2 residual and saturate on
  // carry since sqrt(c2_norm) < 1 strictly for c2_norm < 2^128:
  Frac128 res({0, s1});
  if (neg1)
    return res - Frac128(corr1.val);
  Frac128 sum = res + Frac128(corr1.val);
  return (sum < res) ? Frac128({~0ULL, ~0ULL}) : sum;
}

// Compute normalized s = sqrt(1 - x^2) as (s_norm in [1/2, 1), exp_s),
// where bit 127 of s_norm has weight 2^exp_s (valid for 2^-7 <= |x| < 1).
LIBC_COLD LIBC_INLINE Frac128 compute_sqrt_1_minus_x2(uint64_t x_abs,
                                                      int &exp_s) {
  uint32_t exp_biased =
      static_cast<uint32_t>(x_abs >> fputil::FPBits<double>::FRACTION_LEN);
  uint64_t m_x = (x_abs & fputil::FPBits<double>::FRACTION_MASK) |
                 (1ULL << fputil::FPBits<double>::FRACTION_LEN);

  UInt<128> c2_raw;
  int raw_lsb_exp;
  if (exp_biased == fputil::FPBits<double>::EXP_BIAS - 1u) {
    // 0.5 <= |x| < 1: compute (1 - |x|) * (1 + |x|) exactly in UInt<128>
    // with no cancellation loss even near |x| = 1.
    uint64_t one_minus_x = (1ULL << 53) - m_x;
    uint64_t one_plus_x = (1ULL << 53) + m_x;
    c2_raw = UInt<128>(one_minus_x) * UInt<128>(one_plus_x);
    raw_lsb_exp = -106;
  } else {
    // 2^-7 <= |x| < 0.5: 1 - x^2 in (0.75, 1), exact in UInt<128> with
    // lsb = 2^-128.
    int exp_x = static_cast<int>(exp_biased) - fputil::FPBits<double>::EXP_BIAS;
    UInt<128> x_sq = UInt<128>(m_x) * UInt<128>(m_x);
    unsigned sh = static_cast<unsigned>(24 + 2 * exp_x);
    c2_raw = UInt<128>(0) - (x_sq << sh);
    raw_lsb_exp = -128;
  }

  int lz = c2_raw.val[1] ? cpp::countl_zero(c2_raw.val[1])
                         : (64 + cpp::countl_zero(c2_raw.val[0]));
  int e_c2 = raw_lsb_exp + 127 - lz;
  // Scale c2_norm into [1/4, 1) with even top exponent 2 * k_half so
  // sqrt(c2_norm) lies in [1/2, 1) and bit 127 has weight 2^(k_half - 1).
  // Note: when e_c2 is even, exp_biased == EXP_BIAS - 1 and c2_raw < 2^106,
  // so lz >= 22 >= 1.
  int k_half;
  UInt<128> c2_norm;
  if ((e_c2 & 1) != 0) {
    k_half = (e_c2 + 1) >> 1;
    c2_norm = c2_raw << static_cast<size_t>(lz);
  } else {
    k_half = (e_c2 + 2) >> 1;
    c2_norm = c2_raw << static_cast<size_t>(lz - 1);
  }
  exp_s = k_half - 1;
  return frac128_sqrt_norm(c2_norm);
}

// Compute the small-argument correction coefficient:
//   asin_coeff(x^2) = (asin(x) - x) / x^3
//                   = 1 / (s * (1 + s)) - P_atan(y^2) / s^3,
// where:
//   s = sqrt(1 - x^2) in [1 - 2^-15, 1)
//   y = x / s
//   P_atan(y^2) = (y - atan(y)) / y^3 = eval_atan_poly_128(y^2).
// Valid for |x| < 2^-7 (x_sq < 2^-14), returned in Frac128 with lsb = 2^-128.
LIBC_COLD LIBC_INLINE Frac128 eval_asin_small_coeff_128(const Frac128 &x_sq) {
  using namespace atan_double_internal;
  // c2 = 1 - x^2 in (1 - 2^-14, 1) (lsb = 2^-128)
  UInt<128> c2 = UInt<128>(0) - UInt<128>(x_sq);
  // s ~ sqrt(1 - x^2) in [1 - 2^-15, 1) (lsb = 2^-128)
  Frac128 s = frac128_sqrt_norm(c2);
  // r_half ~ 1 / (2 * s) in [1/2, 1) (lsb = 2^-128)
  Frac128 r_half = frac128_recip_half(s);
  // r_half_sq ~ 1 / (4 * s^2) (lsb = 2^-128)
  Frac128 r_half_sq = r_half * r_half;
  // y_sq ~ x^2 / s^2 = 4 * x^2 * r_half^2 (lsb = 2^-128)
  Frac128 y_sq = (x_sq * r_half_sq) << 2;
  // p_atan ~ 1/3 - y^2/5 + y^4/7 - ... + y^24/27 (lsb = 2^-128)
  Frac128 p_atan = eval_atan_poly_128(y_sq);
  // inv_s3_div8 ~ 1 / (8 * s^3) (lsb = 2^-128)
  Frac128 inv_s3_div8 = r_half_sq * r_half;
  // term2 ~ P_atan(y^2) / s^3 = 8 * p_atan * r_half^3 (lsb = 2^-128)
  Frac128 term2 = (p_atan * inv_s3_div8) << 3;
  // one_plus_s_half ~ (1 + s) / 2 in [1 - 2^-16, 1) (lsb = 2^-128)
  Frac128 one_plus_s_half = Frac128({0, 1ULL << 63}) + (s >> 1);
  // inv_one_plus_s ~ 1 / (1 + s) (lsb = 2^-128)
  Frac128 inv_one_plus_s = frac128_recip_half(one_plus_s_half);
  // term1 ~ 1 / (s * (1 + s)) = 2 * r_half * (1 / (1 + s)) (lsb = 2^-128)
  Frac128 term1 = (r_half * inv_one_plus_s) << 1;
  // asin_coeff(x^2) ~ term1 - term2 (lsb = 2^-128)
  return term1 - term2;
}

// Accurate 128-bit fixed-point evaluation for double-precision asin(x)
// (is_acos == false, 0x1.7137449123ef6p-26 <= |x| < 1) and acos(x)
// (is_acos == true, 0x1.cb3b399d747f3p-55 <= |x| < 1):
// - |x| < 2^-7:
//     For asin, keep x_norm exact and evaluate x^3 * eval_asin_small_coeff_128
//     shifted right by shift >= 14 (>= 135 relative bits, above the 126.1-bit
//     worst case). For acos, evaluate pi/2 -+ asin(|x|) at lsb = 2^-126
//     (>= 125 bits, above the 116.2-bit worst case).
// - 2^-7 <= |x| < 1:
//     Reduce to atan2(x, sqrt(1 - x^2)) for asin and atan2(sqrt(1 - x^2), x)
//     for acos using atan_ratio_eval_f128 (> 123 absolute bits, above the
//     120.9-bit asin and 111.7-bit acos worst cases), with a normalized
//     small-ratio branch for acos near +1 (exp_diff >= 7, >= 123 relative
//     bits).
LIBC_COLD LIBC_NOINLINE LIBC_INLINE double
asin_acos_accurate_128(uint64_t x_abs, Sign x_sign, bool is_acos) {
  using namespace atan_double_internal;

  uint32_t exp_biased =
      static_cast<uint32_t>(x_abs >> fputil::FPBits<double>::FRACTION_LEN);
  uint64_t m_x = (x_abs & fputil::FPBits<double>::FRACTION_MASK) |
                 (1ULL << fputil::FPBits<double>::FRACTION_LEN);
  int exp_x = static_cast<int>(exp_biased) - fputil::FPBits<double>::EXP_BIAS;
  // x_norm = |x| (bit 127 = 2^exp_x, lsb = 2^(exp_x - 127))
  Frac128 x_norm({0, m_x << 11});

  // Small inputs: |x| < 2^-7 (exp_biased < 0x3f8).
  if (exp_biased < 0x3f8u) {
    if (!is_acos) {
      // asin(x): exp_x in [-26, -8], shift = -2 * exp_x - 2 in [14, 50].
      // x_sq_norm = x^2 (lsb = 2^(2 * exp_x - 126))
      Frac128 x_sq_norm = x_norm * x_norm;
      unsigned shift = static_cast<unsigned>(-2 * exp_x - 2);
      // x_sq = x^2 (lsb = 2^-128)
      Frac128 x_sq = x_sq_norm >> shift;
      // asin_coeff ~ (asin(x) - x) / x^3 (lsb = 2^-128)
      Frac128 asin_coeff = eval_asin_small_coeff_128(x_sq);
      // x_3_norm = |x|^3 (lsb = 2^(3 * exp_x - 125))
      Frac128 x_3_norm = x_norm * x_sq_norm;
      // poly_norm ~ |x|^3 * asin_coeff (lsb = 2^(3 * exp_x - 125))
      Frac128 poly_norm = x_3_norm * asin_coeff;
      // poly_hi ~ |x|^3 * asin_coeff aligned with x_norm
      // (lsb = 2^(exp_x - 127))
      Frac128 poly_hi = poly_norm >> shift;
      // Shifted-out low bits of poly_norm (lsb = 2^(exp_x - 255))
      Frac128 poly_rem = poly_norm << (128u - shift);
      uint64_t has_rem =
          ((poly_rem.val[0] | poly_rem.val[1]) != 0) ? 1ULL : 0ULL;

      // total ~ |asin(x)| = |x| + |x|^3 * asin_coeff (lsb = 2^(exp_x - 127))
      Frac128 total = x_norm + poly_hi;
      if (total < x_norm) {
        // Carry out of bit 127: shift right by 1 (lsb = 2^(exp_x - 126)).
        has_rem |= (total.val[0] & 1ULL);
        total = total >> 1;
        total.val[1] |= (1ULL << 63);
        return round_frac128_to_double(total, static_cast<int>(exp_biased) + 1,
                                       has_rem, x_sign);
      }
      return round_frac128_to_double(total, static_cast<int>(exp_biased),
                                     has_rem, x_sign);
    }

    // acos(x) = pi/2 - sign(x) * asin(|x|) at lsb = 2^-126.
    // exp_x in [-55, -8], sh_x = 1 - exp_x in [9, 56].
    unsigned sh_x = static_cast<unsigned>(1 - exp_x);
    // asin_126 ~ |x| (lsb = 2^-126)
    Frac128 asin_126 = x_norm >> sh_x;
    // For exp_x < -42, |x|^3 / 6 < 2^-128 << 2^-126.
    if (exp_x >= -42) {
      // x_sq_norm = x^2 (lsb = 2^(2 * exp_x - 126))
      Frac128 x_sq_norm = x_norm * x_norm;
      unsigned shift = static_cast<unsigned>(-2 * exp_x - 2);
      // x_sq = x^2 (lsb = 2^-128)
      Frac128 x_sq = x_sq_norm >> shift;
      // asin_coeff ~ (asin(x) - x) / x^3 (lsb = 2^-128)
      Frac128 asin_coeff = eval_asin_small_coeff_128(x_sq);
      // poly_norm ~ |x|^3 * asin_coeff (lsb = 2^(3 * exp_x - 125))
      Frac128 poly_norm = (x_norm * x_sq_norm) * asin_coeff;
      // Align poly_norm to lsb = 2^-126 (bit 127 = 2^1):
      unsigned sh_p = static_cast<unsigned>(-3 * exp_x - 1); // in [23, 125]
      asin_126 += poly_norm >> sh_p;
    }
    // total ~ acos(x) (lsb = 2^-126)
    Frac128 total = x_sign.is_neg() ? (PI_OVER_2_F128 + asin_126)
                                    : (PI_OVER_2_F128 - asin_126);
    return round_frac128_to_double(total, fputil::FPBits<double>::EXP_BIAS + 1,
                                   0, Sign::POS);
  }

  // Main range: 2^-7 <= |x| < 1.
  int exp_s;
  // s_norm ~ sqrt(1 - x^2) (bit 127 = 2^exp_s, lsb = 2^(exp_s - 127))
  Frac128 s_norm = compute_sqrt_1_minus_x2(x_abs, exp_s);

  if (!is_acos) {
    // asin(x) = sign(x) * atan2(|x|, s).
    bool recip = (exp_x > exp_s) || (exp_x == exp_s && x_norm > s_norm);
    unsigned exp_diff =
        static_cast<unsigned>(recip ? (exp_x - exp_s) : (exp_s - exp_x));
    const Frac128 &max_norm = recip ? x_norm : s_norm;
    const Frac128 &min_norm = recip ? s_norm : x_norm;
    // atan_ratio ~ atan(min(|x|, s) / max(|x|, s)) (lsb = 2^-126)
    Frac128 atan_ratio = atan_ratio_eval_f128(max_norm, min_norm, exp_diff);
    // total ~ |asin(x)| (lsb = 2^-126)
    Frac128 total = recip ? (PI_OVER_2_F128 - atan_ratio) : atan_ratio;
    return round_frac128_to_double(total, fputil::FPBits<double>::EXP_BIAS + 1,
                                   0, x_sign);
  }

  // acos(x) = atan2(s, x).
  bool x_neg = x_sign.is_neg();
  bool recip = (exp_x < exp_s) || (exp_x == exp_s && x_norm < s_norm);
  unsigned exp_diff =
      static_cast<unsigned>(recip ? (exp_s - exp_x) : (exp_x - exp_s));
  const Frac128 &max_norm = recip ? s_norm : x_norm;
  const Frac128 &min_norm = recip ? x_norm : s_norm;

  // Near +1: acos(x) = atan(s / x) < 2^-7. Keep normalized in [1/2, 1) for
  // >= 123 relative bits up to x = 1 - 2^-53.
  if (!x_neg && !recip && exp_diff >= 7u) {
    bool min_ge_max = min_norm >= max_norm;
    // min_adj in [1/4, 1) (lsb = 2^-128) so min_adj / max_norm in [1/2, 1)
    Frac128 min_adj = min_ge_max ? (min_norm >> 1) : min_norm;
    int exp_q = min_ge_max ? (1 - static_cast<int>(exp_diff))
                           : -static_cast<int>(exp_diff);
    // r_128 ~ 1 / (2 * max_norm) (lsb = 2^-128)
    Frac128 r_128 = frac128_recip_half(max_norm);
    // r_norm ~ s / x (bit 127 = 2^(exp_q - 1), lsb = 2^(exp_q - 128))
    Frac128 r_norm = (min_adj * r_128) << 1;

    unsigned shift = static_cast<unsigned>(-2 * exp_q); // in [12, 54]
    // r_sq_norm ~ (s / x)^2 (lsb = 2^(2 * exp_q - 128))
    Frac128 r_sq_norm = r_norm * r_norm;
    // r_sq ~ (s / x)^2 (lsb = 2^-128)
    Frac128 r_sq = r_sq_norm >> shift;
    // p ~ 1/3 - r^2/5 + r^4/7 - ... + r^24/27 (lsb = 2^-128)
    Frac128 p = eval_atan_poly_128(r_sq);
    // poly_norm ~ (s / x)^3 * P(r^2) (lsb = 2^(3 * exp_q - 128))
    Frac128 poly_norm = (r_norm * r_sq_norm) * p;
    // total ~ atan(s / x) (lsb = 2^(exp_q - 128))
    Frac128 total = r_norm - (poly_norm >> shift);
    return round_frac128_to_double(
        total, fputil::FPBits<double>::EXP_BIAS + exp_q - 1, 0, Sign::POS);
  }

  // atan_ratio ~ atan(min(s, |x|) / max(s, |x|)) (lsb = 2^-126)
  Frac128 atan_ratio = atan_ratio_eval_f128(max_norm, min_norm, exp_diff);
  // total ~ acos(x) (lsb = 2^-126)
  Frac128 total;
  if (!x_neg)
    total = recip ? (PI_OVER_2_F128 - atan_ratio) : atan_ratio;
  else
    total = recip ? (PI_OVER_2_F128 + atan_ratio) : (PI_F128 - atan_ratio);
  return round_frac128_to_double(total, fputil::FPBits<double>::EXP_BIAS + 1, 0,
                                 Sign::POS);
}

} // namespace asin_double_internal
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_ASIN_ACCURATE_128_H
