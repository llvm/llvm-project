//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Integer-only implementation of single-precision hypotf.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF_INTEGER_EVAL_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF_INTEGER_EVAL_H

#include "hdr/fenv_macros.h"
#include "src/__support/CPP/bit.h"
#include "src/__support/CPP/type_traits.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/except_value_utils.h"
#include "src/__support/FPUtil/rounding_mode.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/hypot_utils.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace integer_eval {

namespace hypotf_integer_internal {

struct ISqrtResult50 {
  uint32_t root;
  uint32_t rem;
};

// Exact integer square root for sum in [2^(2*root_msb), 2^(2*root_msb + 2)),
// 1 <= root_msb <= 24, using 32-bit integer Newton reciprocal square root
// without lookup tables.
// Returns root = floor(sqrt(sum)) and rem = sum - root^2.
//
// Error analysis:
//   Let:
//     s = sum * 2^(-2 * root_msb) in [1, 4)
//     x = x32 * 2^-30 in [1, 4 - 2^-30]
//     r32 = rsqrt_q31(x32)  (|r32 * 2^-31 * sqrt(x) - 1| < 4 * 2^-31)
//   Then for 1 <= root_msb <= 24 (sqrt(sum) < 2^25):
//     y_real = x32 * r32 * 2^(root_msb - 61)
//     y_real - sqrt(sum) in (-0.08, +0.07]
//   so y = floor(y_real) satisfies y - floor(sqrt(sum)) in {-1, 0, +1}, and
//   int32_t(uint32_t(sum) - y * y) recovers the exact signed residual with at
//   most a single +/-1 adjustment.
LIBC_ALWAYS_INLINE constexpr ISqrtResult50 isqrt_u50(uint64_t sum,
                                                     int root_msb) {
  uint32_t x32 = (root_msb >= 15)
                     ? static_cast<uint32_t>(
                           sum >> static_cast<unsigned>(2 * root_msb - 30))
                     : (static_cast<uint32_t>(sum)
                        << static_cast<unsigned>(30 - 2 * root_msb));

  uint32_t r32 = hypot_internal::rsqrt_q31(x32);
  uint32_t y = static_cast<uint32_t>((static_cast<uint64_t>(x32) * r32) >>
                                     static_cast<unsigned>(61 - root_msb));

  int32_t rem = static_cast<int32_t>(static_cast<uint32_t>(sum) - y * y);
  if (rem < 0) {
    rem += static_cast<int32_t>((y << 1) - 1U);
    --y;
  } else if (rem >= static_cast<int32_t>((y << 1) + 1U)) {
    rem -= static_cast<int32_t>((y << 1) + 1U);
    ++y;
  }
  return {y, static_cast<uint32_t>(rem)};
}

LIBC_NOINLINE LIBC_COLD LIBC_INLINE LIBC_CONSTEXPR_DEFAULT float
hypotf_special(float x, float y) {
  using FPBits = fputil::FPBits<float>;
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

} // namespace hypotf_integer_internal

// Integer-only correctly rounded single-precision hypotf(x, y) for all four
// IEEE 754 rounding modes using exact 50-bit alignment and 32-bit integer
// Newton square root without lookup tables.
LIBC_ALWAYS_INLINE LIBC_CONSTEXPR_DEFAULT float hypotf(float x, float y) {
  using FPBits = fputil::FPBits<float>;

  constexpr uint32_t SIGN_MASK = 1U << 31;
  constexpr uint32_t EXP_INF = 0x7F80'0000U;
  constexpr uint32_t FRAC_MASK = 0x007F'FFFFU;
  constexpr uint32_t ONE = 1U << 24;

  uint32_t x_abs = FPBits(x).uintval() & ~SIGN_MASK;
  uint32_t y_abs = FPBits(y).uintval() & ~SIGN_MASK;

  bool x_larger = x_abs >= y_abs;
  uint32_t a_abs = x_larger ? x_abs : y_abs;
  uint32_t b_abs = x_larger ? y_abs : x_abs;

  if (LIBC_UNLIKELY(a_abs >= EXP_INF))
    return hypotf_integer_internal::hypotf_special(x, y);

  if (LIBC_UNLIKELY(b_abs == 0U))
    return FPBits(a_abs).get_val();

  uint32_t a_exp = a_abs >> 23;
  uint32_t b_exp = b_abs >> 23;

  // When a is normal and a_exp - b_exp >= 13 (including subnormal b when
  // a_exp >= 13):
  //   0 < sqrt(a^2 + b^2) - |a| < b^2 / (2 * |a|) < ulp(a) / 4 < ulp(a) / 2.
  if (LIBC_UNLIKELY(a_exp != 0 && (a_exp - b_exp) >= 13U))
    return fputil::round_from_bits<float>(a_exp, a_abs & FRAC_MASK, false,
                                          true);

  // Shift significands left by 1 bit to include the half-ULP rounding bit.
  uint32_t a_mant = (a_abs & FRAC_MASK) << 1;
  uint32_t b_mant = (b_abs & FRAC_MASK) << 1;
  uint32_t out_exp = a_exp;

  int root_msb = 24;
  uint32_t a_exp_eff = a_exp;
  uint32_t b_exp_eff = b_exp;
  if (a_exp != 0) {
    a_mant |= ONE;
  } else {
    root_msb = 31 - cpp::countl_zero(a_mant);
    a_exp_eff = 1U;
  }
  if (b_exp != 0)
    b_mant |= ONE;
  else
    b_exp_eff = 1U;

  uint64_t a_sq = static_cast<uint64_t>(a_mant) * a_mant;
  uint64_t b_sq = static_cast<uint64_t>(b_mant) * b_mant;
  unsigned shift = 2U * (a_exp_eff - b_exp_eff);
  uint64_t b_shifted = b_sq >> shift;
  bool sticky_bits = (b_shifted << shift) != b_sq;
  uint64_t sum = a_sq + b_shifted;

  if (sum >= (1ULL << static_cast<unsigned>(2 * root_msb + 2))) {
    if (LIBC_LIKELY(out_exp != 0)) {
      sticky_bits = sticky_bits || ((sum & 3ULL) != 0);
      sum >>= 2;
      ++out_exp;
      if (LIBC_UNLIKELY(out_exp >= 0xFFU))
        return fputil::set_overflow<float, void>();
    } else {
      ++root_msb;
    }
  }

  auto [y_root, rem] = hypotf_integer_internal::isqrt_u50(sum, root_msb);

  bool round_bit = (y_root & 1U) != 0;
  bool rem_nonzero = sticky_bits || (rem != 0);

  if (y_root >= ONE) {
    y_root -= ONE;
    if (out_exp == 0)
      out_exp = 1U;
  }

#ifndef LIBC_MATH_HAS_NO_EXCEPT
  if (LIBC_UNLIKELY(!cpp::is_constant_evaluated() && out_exp == 0 &&
                    (round_bit || rem_nonzero))) {
    bool underflow = true;
    // IEEE 754 after-rounding tininess at min_normal = 2^-126 = 2^24 * 2^-150:
    // - If y_root <= 2^24 - 2, unbounded 24-bit rounding stays < min_normal.
    // - If y_root == 2^24 - 1, sum = 4 * (a_frac^2 + b_frac^2) = 0 (mod 4)
    //   while (2^24 - 1)^2 = 1 (mod 4), so sqrt(sum) crosses the midpoint
    //   2^24 - 1/2 iff rem >= 2^24 = ONE.
    if constexpr (fputil::UNDERFLOW_AFTER_ROUNDING) {
      if (y_root == (ONE - 1U)) {
        bool above_mid = rem >= ONE;
#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
        underflow = !above_mid;
#else
        int rm = fputil::quick_get_round();
        if (rm == FE_TONEAREST)
          underflow = !above_mid;
        else if (rm == FE_UPWARD)
          underflow = false;
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
      }
    }
    if (underflow)
      fputil::raise_except_if_required(FE_UNDERFLOW | FE_INEXACT);
  }
#endif // !LIBC_MATH_HAS_NO_EXCEPT

  return fputil::round_from_bits<float>(out_exp, y_root >> 1, round_bit,
                                        rem_nonzero);
}

} // namespace integer_eval
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF_INTEGER_EVAL_H
