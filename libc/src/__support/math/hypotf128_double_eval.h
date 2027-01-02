//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Hardware double-precision implementation of hypotf128.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF128_DOUBLE_EVAL_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF128_DOUBLE_EVAL_H

#include "src/__support/CPP/bit.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/double_double.h"
#include "src/__support/FPUtil/except_value_utils.h"
#include "src/__support/FPUtil/float128.h"
#include "src/__support/FPUtil/multiply_add.h"
#include "src/__support/FPUtil/sqrt.h"
#include "src/__support/big_int.h"
#include "src/__support/common.h"
#include "src/__support/frac128.h"
#include "src/__support/frac64.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/macros/properties/cpu_features.h"
#include "src/__support/math/hypotf128_utils.h"
#include "src/__support/uint128.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace double_eval {

namespace hypotf128_double_internal {

using fputil::Float128;

// Extract exact integer y1_hat = r_d * 2^52 from r_d in [1.0, 2.0] without
// floating-point-to-integer conversion instructions.
LIBC_ALWAYS_INLINE uint64_t extract_sqrt_mantissa(double r_d) {
  uint64_t r_bits = cpp::bit_cast<uint64_t>(r_d);
  uint64_t r_mant = (1ULL << 52) | (r_bits & 0x000F'FFFF'FFFF'FFFFULL);
  unsigned r_exp_inc = static_cast<unsigned>((r_bits >> 52) - 1023U);
  return r_mant << r_exp_inc;
}

// Extract exact integer r64 = clamp(r_inv * 2^63, 2^62, 2^63) from
// r_inv = r_d * (1.0 / s_d) in [0.5 - 2^-51, 1.0 + 2^-51].
LIBC_ALWAYS_INLINE uint64_t extract_rsqrt_q63(double r_inv) {
  uint64_t ri_bits = cpp::bit_cast<uint64_t>(r_inv);
  uint64_t ri_mant = (1ULL << 52) | (ri_bits & 0x000F'FFFF'FFFF'FFFFULL);
  unsigned ri_exp = static_cast<unsigned>(ri_bits >> 52);
  if (LIBC_UNLIKELY(ri_exp >= 1023U))
    return 1ULL << 63;
  if (LIBC_UNLIKELY(ri_exp < 1022U))
    return 1ULL << 62;
  return ri_mant << 10;
}

// Inlined rounding for the large exponent difference case (exp_diff >= 57,
// round_bit = 0, sticky = 1). Assumes a_abs is strictly less than
// max_subnormal when subnormal_a is true, so rounding cannot promote to
// min_normal and after-rounding tininess always raises FE_UNDERFLOW.
LIBC_ALWAYS_INLINE Float128
round_large_exp_diff(UInt128 a_abs, [[maybe_unused]] bool subnormal_a) {
  using FPBits = fputil::FPBits<Float128>;
  uint32_t inc = fputil::rounding_increment<double>(/*lsb=*/false,
                                                    /*round_bit=*/false,
                                                    /*sticky=*/true);
  UInt128 res_u = a_abs + inc;
  if (LIBC_UNLIKELY(static_cast<uint64_t>(res_u >> 64) >= (0x7FFFULL << 48)))
    return fputil::set_overflow<Float128, double>();
#ifndef LIBC_MATH_HAS_NO_EXCEPT
  if (LIBC_UNLIKELY(subnormal_a))
    fputil::raise_underflow_except_if_required<double>();
#endif // !LIBC_MATH_HAS_NO_EXCEPT
  return FPBits(res_u).get_val();
}

// Exact integer square root for sum in
// [2^(2*root_msb), 2^(2*root_msb + 2)), 1 <= root_msb <= 113, using Newton
// refinement initialized from hardware double sqrt without integer-to-double
// conversions.
//
// Error analysis for all four IEEE 754 rounding modes:
//   Let:
//     s = sum * 2^(-2 * root_msb) in [1, 4)
//     s_d = trunc53(s) in [1, 4 - 2^-51]
//   Issuing r_d = sqrt(s_d) in [1, 2] and s_inv = 1.0 / s_d in parallel gives
//   r_inv = r_d * s_inv with |r_inv * r_d - 1| < 5 * 2^-52 and:
//     |r_d - sqrt(s)| < (1 + 1 / sqrt(2)) * 2^-52 < 2^-51.
//   Bit-extracting y1_hat = r_d * 2^52 and
//   r64 = clamp(r_inv * 2^63, 2^62, 2^63):
//   - For root_msb <= 52:
//       y = y1_hat >> (52 - root_msb)
//       |y - floor(sqrt(sum))| <= 3.
//   - For 53 <= root_msb <= 113:
//       y1 = y1_hat * 2^(root_msb - 52) = r_d * 2^root_msb
//       |d1| = |sum - y1^2| < 7 * 2^(2 * root_msb - 52)
//     Step 1 (delta1 ~ d1 / (2 * y1) via d1_top * r64) yields y2:
//       - For root_msb <= 100: |y2 - sqrt(sum)| < 2
//         (|y2 - floor(sqrt(sum))| <= 2).
//       - For 101 <= root_msb <= 113: |y2 - sqrt(sum)| < 2^11, so:
//           |d2| = |sum - y2^2| < 2^126 < 2^127  (exact in Int128)
//         and Step 2 (delta2 = (int64_t(d2 >> 64) * r64) >> root_msb) yields:
//           |y - sqrt(sum)| < 1 + 2^-37  (|y - floor(sqrt(sum))| <= 2).
LIBC_INLINE hypotf128_internal::ISqrtResult256 isqrt_u256(const UInt<256> &sum,
                                                          int root_msb) {
  // Extract top 64 bits of sum normalized to [2^62, 2^64) representing s in
  // [1, 4) where sum = s * 2^(2 * root_msb).
  uint64_t s_top = hypotf128_internal::extract_top64_u256(sum, root_msb);
  bool ge2 = (s_top >> 63) != 0;
  uint64_t s_exp = (1023ULL + (ge2 ? 1ULL : 0ULL)) << 52;
  uint64_t s_mant = (s_top >> (ge2 ? 11 : 10)) & 0x000F'FFFF'FFFF'FFFFULL;
  double s_d = cpp::bit_cast<double>(s_exp | s_mant);
  double r_d = fputil::sqrt<double>(s_d);
  double s_inv = 1.0 / s_d;
  uint64_t y1_hat = extract_sqrt_mantissa(r_d);

  UInt128 y{};
  UInt128 sum_lo = static_cast<UInt128>(sum);

  if (root_msb <= 52) {
    y = static_cast<UInt128>(y1_hat >> static_cast<unsigned>(52 - root_msb));
  } else {
    double r_inv = r_d * s_inv;
    uint64_t r64 = extract_rsqrt_q63(r_inv);
    UInt128 y1 = static_cast<UInt128>(y1_hat)
                 << static_cast<unsigned>(root_msb - 52);

    // Step 1: Newton step from the 53-bit seed (reaches > 100 bits).
    int64_t d1_top = 0;
    unsigned delta1_shift = 0;
    if (root_msb <= 55) {
      // sum < 2^112 fits in sum_lo and |sum - y1^2| < 2^61 fits in int64_t.
      Int128 d1 = static_cast<Int128>(sum_lo - y1 * y1);
      d1_top = static_cast<int64_t>(d1);
      delta1_shift = static_cast<unsigned>(64 + root_msb);
    } else {
      unsigned shift_out = static_cast<unsigned>(2 * root_msb - 112);
      UInt128 s_hi = sum.extract_bits<UInt128>(shift_out);
      UInt128 y1_sq_hi =
          (static_cast<UInt128>(y1_hat) * static_cast<UInt128>(y1_hat)) << 8;
      // |s_hi - y1_sq_hi| < 2^63 fits in signed int64_t.
      d1_top = static_cast<int64_t>(s_hi - y1_sq_hi);
      delta1_shift = static_cast<unsigned>(176 - root_msb);
    }
    int64_t delta1 = static_cast<int64_t>(
        (static_cast<Int128>(d1_top) * static_cast<Int128>(r64)) >>
        delta1_shift);
    UInt128 y2 = static_cast<UInt128>(static_cast<Int128>(y1) +
                                      static_cast<Int128>(delta1));

    if (root_msb <= 100) {
      y = y2;
    } else {
      // Step 2: |sum - y2^2| < 2^126 fits exactly in signed Int128.
      Int128 d2 = static_cast<Int128>(sum_lo - y2 * y2);
      int64_t d2_top = static_cast<int64_t>(d2 >> 64);
      // delta2 ~ (d2_top * 2^64) * (r64 / 2^63) / (2 * 2^root_msb)
      //        = d2_top * r64 / 2^root_msb
      int64_t delta2 = static_cast<int64_t>(
          (static_cast<Int128>(d2_top) * static_cast<Int128>(r64)) >> root_msb);
      y = static_cast<UInt128>(static_cast<Int128>(y2) +
                               static_cast<Int128>(delta2));
    }
  }

  // Exact signed 128-bit residual refinement (|y - floor(sqrt(sum))| <= 3).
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

// Accurate pass: exact 256-bit integer-aligned path.
// Assumes finite ordered magnitudes a_abs >= b_abs > 0 with a_exp - b_exp < 57
// (or a_exp == 0 for all-subnormal pairs).
// When has_candidate is true, (cand_exp, cand_v) holds the fast pass's
// approximate root with |v_exact - cand_v| < 11, allowing the accurate pass to
// verify y = cand_v >> cand_shift directly against aligned.sum without
// rerunning isqrt_u256.
LIBC_NOINLINE LIBC_COLD LIBC_INLINE Float128
hypotf128_accurate(UInt128 a_abs, UInt128 b_abs, bool has_candidate = false,
                   int64_t cand_exp = 0, UInt128 cand_v = 0) {
  constexpr UInt128 ONE = UInt128(1) << 113;

  hypotf128_internal::AlignedSum256 aligned =
      hypotf128_internal::align_sum_u256(a_abs, b_abs);
  if (LIBC_UNLIKELY(aligned.overflow))
    return fputil::set_overflow<Float128, double>();

  UInt128 y{};
  UInt128 rem_u{};
  // Reuse the fast-pass candidate root when its binade matches aligned.sum and
  // cand_v did not wrap across 2^128. Because |v_exact - cand_v| < 11 < 2^14:
  //   |y - floor(sqrt(sum))| <= 1
  //   |sum - y^2| < 4 * 2^114 = 2^116 < 2^127.
  bool cand_ok = has_candidate && (cand_v >= (UInt128(1) << 127)) &&
                 ((aligned.out_exp != 0)
                      ? (aligned.out_exp == static_cast<uint64_t>(cand_exp))
                      : (cand_exp <= 1 && aligned.root_msb == 112 + cand_exp));
  if (LIBC_LIKELY(cand_ok)) {
    unsigned cand_shift =
        (aligned.out_exp != 0) ? 14U : static_cast<unsigned>(15 - cand_exp);
    y = cand_v >> cand_shift;
    Int128 rem = static_cast<Int128>(static_cast<UInt128>(aligned.sum) - y * y);
    while (rem < 0) {
      rem += static_cast<Int128>((y << 1) - 1);
      --y;
    }
    while (rem >= static_cast<Int128>((y << 1) + 1)) {
      rem -= static_cast<Int128>((y << 1) + 1);
      ++y;
    }
    rem_u = static_cast<UInt128>(rem);
  } else {
    hypotf128_internal::ISqrtResult256 res =
        isqrt_u256(aligned.sum, aligned.root_msb);
    y = res.root;
    rem_u = res.rem;
  }

  bool round_bit = (static_cast<uint64_t>(y) & 1ULL) != 0;
  bool rem_nonzero = aligned.sticky_bits || (rem_u != 0);
  uint64_t out_exp = aligned.out_exp;

  if (y >= ONE) {
    y -= ONE;
    if (out_exp == 0)
      out_exp = 1;
  }

#ifndef LIBC_MATH_HAS_NO_EXCEPT
  if (LIBC_UNLIKELY(out_exp == 0 && (round_bit || rem_nonzero))) {
    bool underflow = true;
    // IEEE 754 after-rounding tininess at min_normal = 2^-16382 = 2^113 *
    // 2^-16495:
    // When out_exp == 0, both inputs are subnormal and y < ONE = 2^113, where
    //   hypot(a, b) = sqrt(sum) * 2^-16495 < min_normal,
    // and 1 unit of y equals 1 ULP (2^-16495) of the unbounded-exponent binade
    // [2^-16383, 2^-16382).
    // - If y <= 2^113 - 2, unbounded 113-bit rounding stays < min_normal.
    // - If y == 2^113 - 1, sum = 4 * (a_frac^2 + b_frac^2) = 0 (mod 4) while
    //   (2^113 - 1)^2 = 1 (mod 4), so rem_u >= 3 and sqrt(sum) lies strictly in
    //   (2^113 - 1, 2^113), crossing the midpoint 2^113 - 1/2 iff
    //   rem_u >= 2^113. Adding 0.75 (rem_u >= 2^113) or 0.25 (rem_u < 2^113) to
    //   2^53 - 1 carries to 2^53 in the exact rounding modes where unbounded
    //   rounding reaches min_normal (RN/RU for rem_u >= 2^113; RU only for
    //   rem_u < 2^113).
    if constexpr (fputil::UNDERFLOW_AFTER_ROUNDING) {
      if (y == (ONE - 1)) {
        bool above_mid = (rem_u >> 113) != 0;
#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
        underflow = !above_mid;
#else
        constexpr double MAX_UNB = 0x1.fffffffffffffp+52;
        double tail_unb = above_mid ? 0.75 : 0.25;
        LIBC_DO_NOT_OPTIMIZE_ROUNDING(tail_unb);
        underflow = (MAX_UNB + tail_unb) < 0x1.0p+53;
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
      }
    }
    if (underflow)
      fputil::raise_underflow_except_if_required<double>();
  }
#endif // !LIBC_MATH_HAS_NO_EXCEPT

  return fputil::round_from_bits<Float128, double>(
      static_cast<uint32_t>(out_exp), y >> 1, round_bit, rem_nonzero);
}

} // namespace hypotf128_double_internal

// Correctly rounded hypotf128(x, y) = sqrt(x^2 + y^2) for all four IEEE 754
// rounding modes, using a fast pass initialized from double sqrt (Double-Double
// Newton with Frac128 and Frac64) and an exact 256-bit accurate pass.
LIBC_ALWAYS_INLINE fputil::Float128 hypotf128(fputil::Float128 x,
                                              fputil::Float128 y) {
  using fputil::Float128;
  using FPBits = fputil::FPBits<Float128>;

  constexpr UInt128 SIGN_MASK = UInt128(1) << 127;
  constexpr UInt128 EXP_INF = UInt128(0x7FFFULL) << 112;
  constexpr UInt128 FRAC_MASK = (UInt128(1) << 112) - 1;
  constexpr uint64_t FRAC52 = (1ULL << 52) - 1ULL;

  UInt128 x_abs = FPBits(x).uintval() & ~SIGN_MASK;
  UInt128 y_abs = FPBits(y).uintval() & ~SIGN_MASK;

  bool x_larger = x_abs >= y_abs;
  UInt128 a_abs = x_larger ? x_abs : y_abs;
  UInt128 b_abs = x_larger ? y_abs : x_abs;

  if (LIBC_UNLIKELY(a_abs >= EXP_INF))
    return hypotf128_internal::hypotf128_special(x, y);

  if (LIBC_UNLIKELY(b_abs == 0))
    return FPBits(a_abs).get_val();

  int64_t a_exp = static_cast<int64_t>(static_cast<uint64_t>(a_abs >> 112));
  int64_t b_exp = static_cast<int64_t>(static_cast<uint64_t>(b_abs >> 112));

  UInt128 a_norm, b_norm;
  uint64_t da_bits, db_bits;
  unsigned exp_diff;
  if (LIBC_LIKELY(b_exp != 0)) {
    int64_t exp_diff_s = a_exp - b_exp;
    // When a is normal and a_exp - b_exp >= 57:
    //   0 < sqrt(a^2 + b^2) - |a| < b^2 / (2 * |a|) < ulp(a) / 2.
    if (LIBC_UNLIKELY(exp_diff_s >= 57))
      return hypotf128_double_internal::round_large_exp_diff(
          a_abs, /*subnormal_a=*/false);
    exp_diff = static_cast<unsigned>(exp_diff_s);
    // Extract top 53 bits of a and b into double while aligning a_norm and
    // b_norm to bit 127 (15 guard bits) for the 128-bit sum of squares.
    da_bits = (1023ULL << 52) | (static_cast<uint64_t>(a_abs >> 60) & FRAC52);
    db_bits = ((1023ULL - exp_diff) << 52) |
              (static_cast<uint64_t>(b_abs >> 60) & FRAC52);
    a_norm = ((a_abs & FRAC_MASK) | (UInt128(1) << 112)) << 15;
    b_norm = ((b_abs & FRAC_MASK) | (UInt128(1) << 112)) << 15;
  } else {
    // Normalize subnormal b (and subnormal a if a_exp == 0) into [2^127, 2^128)
    // so subnormal inputs also run through the fast pass.
    int lead_b = cpp::bit_width(b_abs) - 1;
    int ns_b = 112 - lead_b;
    b_exp = 1 - ns_b;
    b_norm = b_abs << static_cast<unsigned>(ns_b + 15);
    if (a_exp == 0) {
      int lead_a = cpp::bit_width(a_abs) - 1;
      int ns_a = 112 - lead_a;
      a_exp = 1 - ns_a;
      a_norm = a_abs << static_cast<unsigned>(ns_a + 15);
    } else {
      a_norm = ((a_abs & FRAC_MASK) | (UInt128(1) << 112)) << 15;
    }
    int64_t exp_diff_s = a_exp - b_exp;
    if (LIBC_UNLIKELY(exp_diff_s >= 57)) {
      // Defer max_subnormal to the accurate pass for exact tininess.
      if (LIBC_UNLIKELY(a_abs == (UInt128(1) << 112) - 1))
        return hypotf128_double_internal::hypotf128_accurate(a_abs, b_abs);
      return hypotf128_double_internal::round_large_exp_diff(a_abs, a_exp <= 0);
    }
    exp_diff = static_cast<unsigned>(exp_diff_s);
    da_bits = (1023ULL << 52) | (static_cast<uint64_t>(a_norm >> 75) & FRAC52);
    db_bits = ((1023ULL - exp_diff) << 52) |
              (static_cast<uint64_t>(b_norm >> 75) & FRAC52);
  }

  // Compute double sqrt(s_d) and 1.0 / s_d in parallel while computing the
  // 128-bit upper sum of squares below.
  double da = cpp::bit_cast<double>(da_bits);
  double db = cpp::bit_cast<double>(db_bits);
  double db_sq = db * db;
  double s_d = fputil::multiply_add(da, da, db_sq);
  double r_d = fputil::sqrt<double>(s_d);
  double s_inv = 1.0 / s_d;
  double r_inv = r_d * s_inv;

  // Refine 1 / r_d to > 100 bits and pre-scale into 32-bit integers (avoiding
  // 64-bit float-to-integer conversions on 32-bit targets):
  //   1 / r_d = r_inv + r_inv * e_inv + O(2^-100)
  //   r_lo_32 = int32_t((r_inv * 2^80) * e_inv)   (|r_lo_32| < 2^30)
  //   r3_base = uint32_t(r_inv * (s_inv * 2^31))  (r3_base <= 2^31 + 1)
  double s_inv_31 = s_inv * 0x1.0p31;
  double r_inv_80 = r_inv * 0x1.0p80;
#ifdef LIBC_TARGET_CPU_HAS_FMA_DOUBLE
  double e_inv = fputil::multiply_add(-r_inv, r_d, 1.0);
#else
  fputil::DoubleDouble r_prod = fputil::mul_dd</*ACCURATE=*/true>(r_inv, r_d);
  double e_inv = (1.0 - r_prod.hi) - r_prod.lo;
#endif // LIBC_TARGET_CPU_HAS_FMA_DOUBLE
  double r_lo_scaled = r_inv_80 * e_inv;
  double r3_scaled = r_inv * s_inv_31;
  int32_t r_lo_32 = static_cast<int32_t>(r_lo_scaled);
  uint32_t r3_base = static_cast<uint32_t>(r3_scaled);

  // Compute 128-bit upper sum of squares sum_hi in [2^126, 2^128).
  // Error satisfies 0 <= sum_exact - sum_hi < 5 (carry = 0) or < 2
  // (carry = 1), contributing 0 <= v_exact - 2^64 * sqrt(sum_hi) < 5.
  Frac128 a_f(UInt<128>(a_norm).val);
  Frac128 b_f(UInt<128>(b_norm >> exp_diff).val);
  Frac128 raw_sum = a_f * a_f;
  Frac128 b_sq_hi = b_f * b_f;
  bool carry = raw_sum.add_overflow(b_sq_hi) != 0;
  unsigned carry_u = carry ? 1U : 0U;
  int64_t out_exp = a_exp + static_cast<int64_t>(carry_u);
  Frac128 shifted({(raw_sum.val[0] >> 2) | (raw_sum.val[1] << 62),
                   (1ULL << 62) | (raw_sum.val[1] >> 2)});
  Frac128 sum_hi({carry ? shifted.val[0] : raw_sum.val[0],
                  carry ? shifted.val[1] : raw_sum.val[1]});

  // Compute both rounding increments after sqrt/div are issued so rounding
  // barriers do not separate them. da in [1, 2) and db in [2^-56, 2) imply
  // s = da^2 + db^2 in (1, 8), where da^2 + db^2 = 4 has no dyadic solution
  // and sqrt(2) is irrational, so earlier FP ops already raise FE_INEXACT in
  // RN-only mode.
  fputil::RoundingIncrements incs =
      fputil::rounding_increments<double, /*RaiseInexact=*/false>();

  // Double-Double Newton using Frac128 and Frac64:
  //   y0 = r_d * 2^(63 - carry) in [2^63, 2^64)  (exact 53-bit integer)
  //   diff = sum_hi - y0^2                       (|diff| < 25 * 2^74 < 2^79)
  //   rho = 2^carry / r_d = r64 * 2^-64 + 2^carry * r_lo_32 * 2^-80 + O(2^-100)
  //   v = (y0 << 64) + t1_hi + t1_lo - t2
  //     ~ 2^64 * sqrt(sum_hi) = 2^64 * y0 + diff * rho - diff^2 * rho^3 / 2^128
  //
  // Error bounds for all four IEEE 754 rounding modes (when rd_exp == 0 and
  // ri_exp == 1022, FMA and non-FMA, with or without native int128):
  //   - upper-sum truncation:     [0, +5)
  //   - t1_hi (Frac64 mul):       [0, +2)
  //   - t1_lo truncation + rho:   [-5 / 8, +13 / 8]
  //   - -t2 truncation + r3_base: [-2.54, +1.54]
  //   - cubic remainder:          |rem3| < 2^-18
  // Total: -3.16 < v_exact - v < +10.16.
  uint64_t rd_bits = cpp::bit_cast<uint64_t>(r_d);
  int rd_exp =
      static_cast<int>(rd_bits >> 52) - 1023 - static_cast<int>(carry_u);
  uint64_t y0 = ((1ULL << 52) | (rd_bits & FRAC52)) << 11;

  Frac128 y0_sq(UInt<64>(y0).ful_mul(UInt<64>(y0)).val);
  Frac128 diff = sum_hi - y0_sq;

  uint64_t ri_bits = cpp::bit_cast<uint64_t>(r_inv);
  int ri_exp = static_cast<int>(ri_bits >> 52) + static_cast<int>(carry_u);
  if (LIBC_UNLIKELY((rd_exp | (ri_exp - 1022)) != 0))
    return hypotf128_double_internal::hypotf128_accurate(a_abs, b_abs);

  uint64_t r64 = ((1ULL << 52) | (ri_bits & FRAC52)) << 11;

  // t1_hi = (diff * r64) >> 64 = (d1 * 2) * (r64 >> 1) + ((d0 * r64) >> 64).
  // r64 has low 11 bits zero, so r64 >> 1 is exact and fits in int64_t.
  int64_t d1 = static_cast<int64_t>(diff.val[1]);
  uint64_t d0 = diff.val[0];
  int64_t r63_s = static_cast<int64_t>(r64 >> 1);
  Frac128 t1_a(Int<64>(d1 * 2).ful_mul(Int<64>(r63_s)).val);
  Frac128 t1_b((Frac64(d0) * Frac64(r64)).val[0]);
  Frac128 t1_hi = t1_a + t1_b;

  // diff_48 = diff >> 48 fits in int32_t (|diff_48| < 0.76 * 2^31).
  int32_t diff_48 =
      static_cast<int32_t>((diff.val[1] << 16) | (diff.val[0] >> 48));
  // t1_lo ~ diff * (2^carry * r_inv * e_inv), parallel with t1_hi.
  int64_t t1_lo =
      (static_cast<int64_t>(diff_48) * static_cast<int64_t>(r_lo_32)) >>
      (32U - carry_u);
  Frac128 t1_lo_f(
      {static_cast<uint64_t>(t1_lo), static_cast<uint64_t>(t1_lo >> 63)});

  // t2 ~ diff^2 * rho^3 / 2^128
  //    = ((diff >> 48)^2 >> 31) * r3_base >> (32 - 3 * carry).
  uint64_t diff_sq =
      static_cast<uint64_t>(static_cast<int64_t>(diff_48) * diff_48);
  uint32_t diff_sq_hi = static_cast<uint32_t>(diff_sq >> 31);
  uint64_t t2 =
      (static_cast<uint64_t>(diff_sq_hi) * r3_base) >> (32U - 3U * carry_u);

  UInt128 v =
      static_cast<UInt128>(Frac128({0, y0}) + t1_hi + t1_lo_f - Frac128(t2));

  constexpr int16_t ZIV_LO = -48;
  constexpr int16_t ZIV_HI = 16;
  constexpr uint64_t SUB_OFF = 11;
  constexpr uint64_t SUB_WIDTH = 15;

  // Ziv boundary test: reject v near any ULP or half-ULP boundary (including
  // wraps across 2^127 or 2^128).
  if (LIBC_LIKELY(out_exp >= 1)) {
    if (LIBC_UNLIKELY(out_exp >= 0x7FFF))
      return fputil::set_overflow<Float128, double>();
    uint16_t v_lo16 = static_cast<uint16_t>(static_cast<uint64_t>(v));
    int16_t dd = static_cast<int16_t>(static_cast<uint16_t>(v_lo16 << 2));
    if (LIBC_LIKELY(dd <= ZIV_LO || dd >= ZIV_HI)) {
      bool round_bit = (static_cast<uint64_t>(v) & 0x4000ULL) != 0;
      uint32_t inc = round_bit ? incs.inc1 : incs.inc0;
      UInt128 res_u =
          (static_cast<UInt128>(static_cast<uint64_t>(out_exp - 1)) << 112) +
          (v >> 15) + inc;
      if (LIBC_UNLIKELY(static_cast<uint64_t>(res_u >> 64) >=
                        (0x7FFFULL << 48)))
        return fputil::set_overflow<Float128, double>();
      return FPBits(res_u).get_val();
    }
  } else {
    // Subnormal output: out_exp <= 0, shift = 16 - out_exp in [16, 127].
    unsigned shift = static_cast<unsigned>(16 - out_exp);
    UInt128 half_mask = (UInt128(1) << (shift - 1U)) - 1;
    if (LIBC_LIKELY(((v + SUB_OFF) & half_mask) >= SUB_WIDTH)) {
      bool round_bit = ((v >> (shift - 1U)) & 1) != 0;
      uint32_t inc = round_bit ? incs.inc1 : incs.inc0;
      UInt128 res_u = (v >> shift) + inc;
      // If res_u stays strictly subnormal, after-rounding tininess holds.
      if (LIBC_LIKELY(static_cast<uint64_t>(res_u >> 64) < (1ULL << 48))) {
#ifndef LIBC_MATH_HAS_NO_EXCEPT
        fputil::raise_underflow_except_if_required<double>();
#endif // !LIBC_MATH_HAS_NO_EXCEPT
        return FPBits(res_u).get_val();
      }
    }
  }

  return hypotf128_double_internal::hypotf128_accurate(
      a_abs, b_abs, /*has_candidate=*/true, out_exp, v);
}

} // namespace double_eval
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF128_DOUBLE_EVAL_H
