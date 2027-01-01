//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// 256-bit fixed-point accurate pass for double-precision atan2(y, x).
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_ATAN2_ACCURATE_256_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_ATAN2_ACCURATE_256_H

#include "src/__support/CPP/bit.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/common.h"
#include "src/__support/frac128.h"
#include "src/__support/frac256.h"
#include "src/__support/frac64.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/atan_accurate_128.h"
#include "src/__support/sign.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace atan_double_internal {

// atan(i / 16) for i = 0..16 in Frac256 (lsb = 2^-254):
//   nearestint(atan(i / 16) * 2^254).
LIBC_INLINE_VAR constexpr Frac256 ATAN_I4_F256[17] = {
    Frac256({0x0000000000000000ULL, 0x0000000000000000ULL,
             0x0000000000000000ULL, 0x0000000000000000ULL}), // atan(0/16)
    Frac256({0x70e1ea7e00f12e2cULL, 0x44c6704b3d6752cbULL,
             0xdb2c9e4b7038b835ULL, 0x03feab76e59fbd38ULL}), // atan(1/16)
    Frac256({0x17649abbefdb60bbULL, 0xbc59cabecaecd6c9ULL,
             0x9644bcc4f9f44477ULL, 0x07f56ea6ab0bdb71ULL}), // atan(2/16)
    Frac256({0xaf05a6a4f1e7d72dULL, 0x793ad00d6838a2b2ULL,
             0x47b0b4f881c9c748ULL, 0x0bdcbda5e72d8113ULL}), // atan(3/16)
    Frac256({0xb7a3a767c9449a76ULL, 0x5aa7fa90388b3836ULL,
             0x56dc79ef5f7a217eULL, 0x0fadbafc96406eb1ULL}), // atan(4/16)
    Frac256({0xfeb4b201826098f6ULL, 0x011491f0a165eabfULL,
             0x38b576931a4f5e65ULL, 0x1362773707ebcbcdULL}), // atan(5/16)
    Frac256({0x88e67cb94669211cULL, 0x67b0872ef5ca8ab9ULL,
             0x715464245b9fc890ULL, 0x16f61941e4def08eULL}), // atan(6/16)
    Frac256({0x84cceff1e27bafc5ULL, 0xcdc0081ba42c34e7ULL,
             0xc84f92bd2003ce26ULL, 0x1a64eec3cc23fcb6ULL}), // atan(7/16)
    Frac256({0x1c59e2dcdd2c48e1ULL, 0x6dc282b0e4c39be0ULL,
             0xadfc88bd978751a0ULL, 0x1dac670561bb4f68ULL}), // atan(8/16)
    Frac256({0x1571af73c796d974ULL, 0x3c4557361dd377efULL,
             0x92da8272d8694570ULL, 0x20cafd29b6619f8aULL}), // atan(9/16)
    Frac256({0x3d4f691b44ce27adULL, 0xe46299f8194acdd7ULL,
             0xd720d78599710dd1ULL, 0x23c01757bdfd67e6ULL}), // atan(10/16)
    Frac256({0x1de1d3479d4ebfb9ULL, 0x36b91bc185d22757ULL,
             0x1089be388813fcefULL, 0x268be0399c6f7688ULL}), // atan(11/16)
    Frac256({0xc852199963313bcfULL, 0xb8fc21a27bacae79ULL,
             0x066a1fca915f6b27ULL, 0x292f1f464d3dc249ULL}), // atan(12/16)
    Frac256({0x81101e51f113f74cULL, 0x80dd0ad190fbff89ULL,
             0x051c978bcf9481c2ULL, 0x2bab130e2d363020ULL}), // atan(13/16)
    Frac256({0x28048557d932b94cULL, 0x4f5ebb304531e6a0ULL,
             0xf2cb69548429110fULL, 0x2e014f8af08c679cULL}), // atan(14/16)
    Frac256({0x8dc20519e842cb49ULL, 0x3563ba19ebbd0dbdULL,
             0x227758b11ba4be89ULL, 0x3033a16e2b149990ULL}), // atan(15/16)
    Frac256({0x0082efa98ec4e6c9ULL, 0x4a4093822299f31dULL,
             0x313198a2e0370734ULL, 0x3243f6a8885a308dULL}), // atan(16/16)
};

// pi / 2 and pi in Frac256 with lsb = 2^-254:
//   PI_OVER_2_F256 = nearestint((pi / 2) * 2^254)
//   PI_F256        = nearestint(pi * 2^254) = PI_OVER_2_F256 << 1
LIBC_INLINE_VAR constexpr Frac256
    PI_OVER_2_F256({0x0105df531d89cd91ULL, 0x948127044533e63aULL,
                    0x62633145c06e0e68ULL, 0x6487ed5110b4611aULL});

// Taylor coefficients 1 / (2k + 5) for k = 0..10 (1/5 .. 1/25), lsb = 2^-256:
LIBC_INLINE_VAR constexpr Frac256 ATAN_POLY256_F256[11] = {
    Frac256({0x3333333333333333ULL, 0x3333333333333333ULL,
             0x3333333333333333ULL, 0x3333333333333333ULL}), // 1/5
    Frac256({0x2492492492492492ULL, 0x9249249249249249ULL,
             0x4924924924924924ULL, 0x2492492492492492ULL}), // 1/7
    Frac256({0x1c71c71c71c71c72ULL, 0x71c71c71c71c71c7ULL,
             0xc71c71c71c71c71cULL, 0x1c71c71c71c71c71ULL}), // 1/9
    Frac256({0x5d1745d1745d1746ULL, 0x45d1745d1745d174ULL,
             0x745d1745d1745d17ULL, 0x1745d1745d1745d1ULL}), // 1/11
    Frac256({0x13b13b13b13b13b1ULL, 0xb13b13b13b13b13bULL,
             0x3b13b13b13b13b13ULL, 0x13b13b13b13b13b1ULL}), // 1/13
    Frac256({0x1111111111111111ULL, 0x1111111111111111ULL,
             0x1111111111111111ULL, 0x1111111111111111ULL}), // 1/15
    Frac256({0x0f0f0f0f0f0f0f0fULL, 0x0f0f0f0f0f0f0f0fULL,
             0x0f0f0f0f0f0f0f0fULL, 0x0f0f0f0f0f0f0f0fULL}), // 1/17
    Frac256({0x9435e50d79435e51ULL, 0x35e50d79435e50d7ULL,
             0xe50d79435e50d794ULL, 0x0d79435e50d79435ULL}), // 1/19
    Frac256({0x0c30c30c30c30c31ULL, 0x30c30c30c30c30c3ULL,
             0xc30c30c30c30c30cULL, 0x0c30c30c30c30c30ULL}), // 1/21
    Frac256({0x642c8590b21642c8ULL, 0x90b21642c8590b21ULL,
             0x42c8590b21642c85ULL, 0x0b21642c8590b216ULL}), // 1/23
    Frac256({0xd70a3d70a3d70a3dULL, 0x3d70a3d70a3d70a3ULL,
             0xa3d70a3d70a3d70aULL, 0x0a3d70a3d70a3d70ULL}), // 1/25
};

// Taylor coefficients 1 / (2k + 27) for k = 0..6 (1/27 .. 1/39), lsb = 2^-128:
LIBC_INLINE_VAR constexpr Frac128 ATAN_POLY256_F128[7] = {
    Frac128({0xed097b425ed097b4ULL, 0x097b425ed097b425ULL}), // 1/27
    Frac128({0xd3dcb08d3dcb08d4ULL, 0x08d3dcb08d3dcb08ULL}), // 1/29
    Frac128({0x8421084210842108ULL, 0x0842108421084210ULL}), // 1/31
    Frac128({0x7c1f07c1f07c1f08ULL, 0x07c1f07c1f07c1f0ULL}), // 1/33
    Frac128({0x7507507507507507ULL, 0x0750750750750750ULL}), // 1/35
    Frac128({0x5306eb3e45306eb4ULL, 0x06eb3e45306eb3e4ULL}), // 1/37
    Frac128({0x6906906906906907ULL, 0x0690690690690690ULL}), // 1/39
};

// Taylor coefficients 1 / (2k + 41) for k = 0..5 (1/41 .. 1/51), lsb = 2^-64:
LIBC_INLINE_VAR constexpr uint64_t ATAN_POLY256_F64[6] = {
    0x063e7063e7063e70ULL, // 1/41
    0x05f417d05f417d06ULL, // 1/43
    0x05b05b05b05b05b0ULL, // 1/45
    0x0572620ae4c415caULL, // 1/47
    0x05397829cbc14e5eULL, // 1/49
    0x0505050505050505ULL, // 1/51
};

// Out-of-line Frac256 product so the cold Tier 3 path shares one copy of
// UInt<256>::quick_mul_hi across all polynomial and NR steps.
LIBC_COLD LIBC_NOINLINE LIBC_INLINE Frac256 frac256_mul(const Frac256 &a,
                                                        const Frac256 &b) {
  return a * b;
}

// Evaluate P(u_sq) = 1/3 - u_sq/5 + u_sq^2/7 - ... + u_sq^24/51 using 3-tier
// Horner evaluation (Frac64 -> Frac128 -> Frac256, lsb = 2^-256).
// For |u| <= 2^-5:
//   truncation error of P(u_sq):        < (2^-5)^50 / 53 < 2^-255
//   Frac64 rounding error in P(u_sq):   < 2^-61 * (2^-10)^19 = 2^-251
//   Frac128 rounding error in P(u_sq):  < 2^-125 * (2^-10)^12 = 2^-245
// After multiplying by u^3 (<= 2^-15), total error is < 2^-252.
LIBC_COLD LIBC_INLINE Frac256 eval_atan_poly_256(const Frac256 &u_sq) {
  // u_sq_64 ~ u^2 (lsb = 2^-64)
  Frac64 u_sq_64 = u_sq.to_frac64();
  // p64 ~ 1/41 - u^2/43 + ... - u^10/51 (lsb = 2^-64)
  Frac64 p64(ATAN_POLY256_F64[5]);
  LIBC_LOOP_NOUNROLL
  for (int i = 4; i >= 0; --i)
    p64 = Frac64(ATAN_POLY256_F64[i]) - p64 * u_sq_64;

  // u_sq_128 ~ u^2 (lsb = 2^-128)
  Frac128 u_sq_128 = u_sq.to_frac128();
  // p128 ~ 1/27 - u^2/29 + ... + u^24/51 (lsb = 2^-128)
  Frac128 p128({0, p64.val[0]});
  LIBC_LOOP_NOUNROLL
  for (int i = 6; i >= 0; --i)
    p128 = ATAN_POLY256_F128[i] - p128 * u_sq_128;

  // p256 ~ 1/5 - u^2/7 + ... - u^46/51 (lsb = 2^-256)
  Frac256 p256({0, 0, p128.val[0], p128.val[1]});
  LIBC_LOOP_NOUNROLL
  for (int i = 10; i >= 0; --i)
    p256 = ATAN_POLY256_F256[i] - frac256_mul(p256, u_sq);

  // ONE_THIRD = 1/3 (lsb = 2^-256)
  constexpr Frac256 ONE_THIRD({0x5555555555555555ULL, 0x5555555555555555ULL,
                               0x5555555555555555ULL, 0x5555555555555555ULL});
  // P(u^2) ~ 1/3 - u^2/5 + u^4/7 - ... + u^48/51 (lsb = 2^-256)
  return ONE_THIRD - frac256_mul(p256, u_sq);
}

// Compute r_256 ~ 1 / (2 * den_128) (lsb = 2^-256) for den_128 in [1/2, 1)
// (lsb = 2^-128) by refining the Frac128 reciprocal seed r_128 (~123 bits)
// with one Frac256 NR step (~245 bits).
// Error bound for all rounding modes:
//   |r_256 - 1 / (2 * den_128)| < 2^-244.
LIBC_COLD LIBC_INLINE Frac256 frac256_recip_half(const Frac128 &den_128,
                                                 const Frac128 &r_128) {
  // den_256 = den_128, r_0 = r_128 (lsb = 2^-256)
  Frac256 den_256({0, 0, den_128.val[0], den_128.val[1]});
  Frac256 r_0({0, 0, r_128.val[0], r_128.val[1]});
  // r_256 = 2 * r_0 * (1 - den_256 * r_0) ~ 1 / (2 * den_128) (lsb = 2^-256)
  return frac256_mul(r_0, Frac256(0) - frac256_mul(den_256, r_0)) << 1;
}

// Round a positive Frac256 value `total` to double precision under the active
// rounding mode, where:
//   bit 255 = 2^(base_exp - EXP_BIAS)
//   lsb = 2^(base_exp - EXP_BIAS - 255)
LIBC_COLD LIBC_INLINE double
round_frac256_to_double(Frac256 total, int base_exp, Sign y_sign) {
  // Normalize total so bit 255 is set (lsb = 2^(base_exp - norm_lz - EXP_BIAS
  // - 255)), collapsing the low 128 bits into a single sticky bit:
  int norm_lz = 0;
  for (int i = 3; i >= 0; --i) {
    if (total.val[i] != 0) {
      norm_lz += cpp::countl_zero(total.val[i]);
      break;
    }
    norm_lz += 64;
  }
  total = total << static_cast<size_t>(norm_lz);
  uint64_t sticky = (total.val[0] | total.val[1]) != 0 ? 1ULL : 0ULL;
  return round_frac128_to_double(Frac128({total.val[2], total.val[3]}),
                                 base_exp - norm_lz, sticky, y_sign);
}

// 256-bit accurate fallback for double-precision atan2(y, x) when Frac128
// lands within EPS_128 of a rounding boundary (~244 bits relative precision,
// clearing the hardest ~209-bit small-ratio worst cases). Reuses the reduced
// operands and reciprocal seed computed during atan2_try_accurate_128.
LIBC_COLD LIBC_NOINLINE LIBC_INLINE double
atan2_accurate_256(const Frac128 &max_norm, const Frac128 &min_norm,
                   unsigned exp_diff, bool x_neg, bool recip, Sign y_sign,
                   const AtanRatio128 &state) {
  if (!x_neg && !recip && exp_diff >= 7u) {
    // Small-ratio Quadrant I/IV: min / max = q * 2^exp_q with q in [1/2, 1)
    // and exp_q in [-55, -6].
    bool min_ge_max = min_norm >= max_norm;
    // min_adj in [1/4, 1) (lsb = 2^-128) so min_adj / max_norm in [1/2, 1)
    Frac128 min_adj = min_ge_max ? (min_norm >> 1) : min_norm;
    int exp_q = min_ge_max ? (1 - static_cast<int>(exp_diff))
                           : -static_cast<int>(exp_diff);
    // r_256 ~ 1 / (2 * max_norm) (lsb = 2^-256)
    Frac256 r_256 = frac256_recip_half(max_norm, state.r_128);
    // min_256 = min_adj (lsb = 2^-256)
    Frac256 min_256({0, 0, min_adj.val[0], min_adj.val[1]});
    // r_norm ~ min / max (bit 255 = 2^(exp_q - 1), lsb = 2^(exp_q - 256))
    Frac256 r_norm = frac256_mul(min_256, r_256) << 1;

    unsigned shift = static_cast<unsigned>(-2 * exp_q); // in [12, 110]
    // r_sq_norm ~ (min / max)^2 (lsb = 2^(2 * exp_q - 256))
    Frac256 r_sq_norm = frac256_mul(r_norm, r_norm);
    // r_sq ~ (min / max)^2 (lsb = 2^-256)
    Frac256 r_sq = r_sq_norm >> shift;
    // p ~ 1/3 - r^2/5 + r^4/7 - ... + r^48/51 (lsb = 2^-256)
    Frac256 p = eval_atan_poly_256(r_sq);
    // poly_norm ~ (min / max)^3 * P(r^2) (lsb = 2^(3 * exp_q - 256))
    Frac256 poly_norm = frac256_mul(frac256_mul(r_norm, r_sq_norm), p);
    // poly_hi ~ (min / max)^3 * P(r^2) aligned with r_norm
    // (lsb = 2^(exp_q - 256))
    Frac256 poly_hi = poly_norm >> shift;

    // total ~ atan(min / max) (lsb = 2^(exp_q - 256))
    Frac256 total = r_norm - poly_hi;
    return round_frac256_to_double(
        total, fputil::FPBits<double>::EXP_BIAS + exp_q - 1, y_sign);
  }

  // Main range or nonzero base constant: reuse 16-interval reduced operands
  // and 128-bit reciprocal seed from atan2_try_accurate_128.
  // r_256 ~ 1 / (2 * state.den_128) (lsb = 2^-256)
  Frac256 r_256 = frac256_recip_half(state.den_128, state.r_128);
  // num_256 = state.num_128 (lsb = 2^-256)
  Frac256 num_256({0, 0, state.num_128.val[0], state.num_128.val[1]});
  // u = |num_r / den_r| = 2 * num_256 * r_256 (lsb = 2^-256)
  Frac256 u = frac256_mul(num_256, r_256) << 1;
  // u_sq = u^2 (lsb = 2^-256)
  Frac256 u_sq = frac256_mul(u, u);
  // p ~ 1/3 - u^2/5 + u^4/7 - ... + u^48/51 (lsb = 2^-256)
  Frac256 p = eval_atan_poly_256(u_sq);
  // poly_term ~ u^3/3 - u^5/5 + ... + u^51/51 (lsb = 2^-256)
  Frac256 poly_term = frac256_mul(frac256_mul(u, u_sq), p);
  // atan_u ~ |atan(u)| (lsb = 2^-254)
  Frac256 atan_u = (u - poly_term) >> 2;

  // atan_ratio ~ atan(min / max) (lsb = 2^-254)
  Frac256 atan_ratio = state.u_is_neg ? (ATAN_I4_F256[state.idx4] - atan_u)
                                      : (ATAN_I4_F256[state.idx4] + atan_u);
  // total ~ |atan2(y, x)| (lsb = 2^-254)
  Frac256 total;
  if (!x_neg)
    total = recip ? (PI_OVER_2_F256 - atan_ratio) : atan_ratio;
  else
    total = recip ? (PI_OVER_2_F256 + atan_ratio)
                  : ((PI_OVER_2_F256 << 1) - atan_ratio);

  return round_frac256_to_double(total, fputil::FPBits<double>::EXP_BIAS + 1,
                                 y_sign);
}

// Accurate pass entry point for double-precision atan2(y, x):
// Try Frac128 (~123 bits) first and cascade to Frac256 (~244 bits) only when
// the result is within EPS_128 of a rounding boundary.
LIBC_COLD LIBC_NOINLINE LIBC_INLINE double
atan2_accurate(uint64_t max_m, uint64_t min_m, unsigned exp_diff, bool x_neg,
               bool recip, Sign y_sign) {
  Frac128 max_norm({0, max_m << 11});
  Frac128 min_norm({0, min_m << 11});
  double out;
  AtanRatio128 state;
  if (LIBC_LIKELY(atan2_try_accurate_128(max_norm, min_norm, exp_diff, x_neg,
                                         recip, y_sign, out, state)))
    return out;
  return atan2_accurate_256(max_norm, min_norm, exp_diff, x_neg, recip, y_sign,
                            state);
}

// Accurate pass entry point for normal hot-path inputs (taking only y and x
// so the hot path keeps only 2 values live and avoids callee-saved spills).
LIBC_COLD LIBC_NOINLINE LIBC_INLINE double atan2_accurate_normal(double y,
                                                                 double x) {
  fputil::FPBits<double> x_bits(x), y_bits(y);
  uint64_t x_abs = x_bits.abs().uintval();
  uint64_t y_abs = y_bits.abs().uintval();
  bool recip = x_abs < y_abs;
  uint64_t max_abs = recip ? y_abs : x_abs;
  uint64_t min_abs = recip ? x_abs : y_abs;
  unsigned exp_diff =
      static_cast<unsigned>((max_abs >> fputil::FPBits<double>::FRACTION_LEN) -
                            (min_abs >> fputil::FPBits<double>::FRACTION_LEN));
  uint64_t max_m = (max_abs & fputil::FPBits<double>::FRACTION_MASK) |
                   (1ULL << fputil::FPBits<double>::FRACTION_LEN);
  uint64_t min_m = (min_abs & fputil::FPBits<double>::FRACTION_MASK) |
                   (1ULL << fputil::FPBits<double>::FRACTION_LEN);
  return atan2_accurate(max_m, min_m, exp_diff, x_bits.is_neg(), recip,
                        y_bits.sign());
}

} // namespace atan_double_internal
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_ATAN2_ACCURATE_256_H
