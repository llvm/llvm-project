//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Integer-only implementation of double-precision hypot.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_HYPOT_INTEGER_EVAL_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_HYPOT_INTEGER_EVAL_H

#include "hdr/fenv_macros.h"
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
#include "src/__support/uint128.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace integer_eval {

namespace hypot_integer_internal {

// Integer Newton square root for sum in
// [2^(2*root_msb), 2^(2*root_msb + 2)), 1 <= root_msb <= 53.
// Returns:
//   root = floor(sqrt(sum)) in [2^root_msb, 2^(root_msb + 1))
//   rem = sum - root^2.
LIBC_ALWAYS_INLINE constexpr hypot_internal::ISqrtResult108
isqrt_u108(UInt128 sum, int root_msb) {
  uint32_t x32 = hypot_internal::extract_top32_u108(sum, root_msb);
  uint32_t r32 = hypot_internal::rsqrt_q31(x32);
  return hypot_internal::isqrt_u108_from_rsqrt(sum, root_msb, x32, r32);
}

} // namespace hypot_integer_internal

// Integer-only correctly rounded double-precision hypot(x, y) for all four
// IEEE 754 rounding modes using exact 108-bit alignment and 32-bit integer
// Newton square root.
LIBC_ALWAYS_INLINE LIBC_CONSTEXPR_DEFAULT double hypot(double x, double y) {
  using FPBits = fputil::FPBits<double>;

  constexpr uint64_t SIGN_MASK = 1ULL << 63;
  constexpr uint64_t EXP_INF = 0x7FFULL << 52;
  constexpr uint64_t FRAC_MASK = (1ULL << 52) - 1ULL;
  constexpr uint64_t ONE = 1ULL << 53;

  uint64_t x_abs = FPBits(x).uintval() & ~SIGN_MASK;
  uint64_t y_abs = FPBits(y).uintval() & ~SIGN_MASK;

  bool x_larger = x_abs >= y_abs;
  uint64_t a_abs = x_larger ? x_abs : y_abs;
  uint64_t b_abs = x_larger ? y_abs : x_abs;

  if (LIBC_UNLIKELY(a_abs >= EXP_INF))
    return hypot_internal::hypot_special(x, y);

  if (LIBC_UNLIKELY(b_abs == 0))
    return FPBits(a_abs).get_val();

  uint16_t a_exp = static_cast<uint16_t>(a_abs >> 52);
  uint16_t b_exp = static_cast<uint16_t>(b_abs >> 52);

  // When a is normal and a_exp - b_exp >= 28 (including subnormal b when
  // a_exp >= 28):
  //   0 < sqrt(a^2 + b^2) - |a| < b^2 / (2 * |a|) < ulp(a) / 8 < ulp(a) / 2.
  if (LIBC_UNLIKELY(a_exp != 0 && static_cast<unsigned>(a_exp - b_exp) >= 28U))
    return fputil::round_from_bits<double>(a_exp, a_abs & FRAC_MASK, false,
                                           true);

  hypot_internal::AlignedSum108 aligned =
      hypot_internal::align_sum_u108(a_abs, b_abs);
  if (LIBC_UNLIKELY(aligned.overflow))
    return fputil::set_overflow<double, void>();

  auto [y_root, rem] =
      hypot_integer_internal::isqrt_u108(aligned.sum, aligned.root_msb);

  bool round_bit = (y_root & 1ULL) != 0;
  bool rem_nonzero = aligned.sticky_bits || (rem != 0);
  uint16_t out_exp = aligned.out_exp;

  if (y_root >= ONE) {
    y_root -= ONE;
    if (out_exp == 0)
      out_exp = 1U;
  }

#ifndef LIBC_MATH_HAS_NO_EXCEPT
  if (LIBC_UNLIKELY(!cpp::is_constant_evaluated() && out_exp == 0 &&
                    (round_bit || rem_nonzero))) {
    bool underflow = true;
    // IEEE 754 after-rounding tininess at min_normal = 2^-1022 = 2^53 *
    // 2^-1075:
    // When out_exp == 0, both inputs are subnormal and y_root < 2^53, so
    //   hypot(a, b) = sqrt(sum) * 2^-1075 < 2^53 * 2^-1075 = min_normal,
    // where 1 unit of y_root equals 1 ULP (2^-1075) of the unbounded-exponent
    // binade [2^-1023, 2^-1022).
    // - If y_root <= 2^53 - 2, unbounded 53-bit rounding stays < min_normal.
    // - If y_root == 2^53 - 1, sum = 4 * (a_frac^2 + b_frac^2) = 0 (mod 4)
    //   while (2^53 - 1)^2 = 1 (mod 4), so rem >= 3 and sqrt(sum) crosses the
    //   midpoint 2^53 - 1/2 iff rem >= 2^53 = ONE.
    if constexpr (fputil::UNDERFLOW_AFTER_ROUNDING) {
      if (y_root == (ONE - 1ULL)) {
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

  return fputil::round_from_bits<double>(out_exp, y_root >> 1, round_bit,
                                         rem_nonzero);
}

} // namespace integer_eval
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_HYPOT_INTEGER_EVAL_H
