//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Integer-only implementation of hypotf128.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF128_INTEGER_EVAL_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF128_INTEGER_EVAL_H

#include "hdr/fenv_macros.h"
#include "src/__support/CPP/type_traits.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/except_value_utils.h"
#include "src/__support/FPUtil/float128.h"
#include "src/__support/FPUtil/rounding_mode.h"
#include "src/__support/big_int.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/hypotf128_utils.h"
#include "src/__support/uint128.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace integer_eval {

namespace hypotf128_integer_internal {

// Integer Newton square root for sum in
// [2^(2*root_msb), 2^(2*root_msb + 2)), 1 <= root_msb <= 113.
// Returns:
//   root = floor(sqrt(sum)) in [2^root_msb, 2^(root_msb + 1))
//   rem = sum - root^2.
LIBC_INLINE constexpr hypotf128_internal::ISqrtResult256
isqrt_u256(const UInt<256> &sum, int root_msb) {
  uint64_t s_top = hypotf128_internal::extract_top64_u256(sum, root_msb);
  uint64_t r64 = hypotf128_internal::rsqrt_q63(s_top);
  return hypotf128_internal::isqrt_u256_from_rsqrt(sum, root_msb, s_top, r64);
}

} // namespace hypotf128_integer_internal

// Integer-only correctly rounded hypotf128(x, y) for all four IEEE 754
// rounding modes using exact 256-bit alignment and integer Newton square root.
LIBC_ALWAYS_INLINE LIBC_CONSTEXPR_DEFAULT fputil::Float128
hypotf128(fputil::Float128 x, fputil::Float128 y) {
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
  uint64_t exp_diff = a_exp - b_exp;

  // When a is normal and a_exp - b_exp >= 57:
  //   0 < sqrt(a^2 + b^2) - |a| < b^2 / (2 * |a|) < ulp(a) / 4 < ulp(a) / 2.
  if (LIBC_UNLIKELY(a_exp != 0 && exp_diff >= 57))
    return fputil::round_from_bits<Float128>(static_cast<uint32_t>(a_exp),
                                             a_abs & FRAC_MASK, false, true);

  hypotf128_internal::AlignedSum256 aligned =
      hypotf128_internal::align_sum_u256(a_abs, b_abs);
  if (LIBC_UNLIKELY(aligned.overflow))
    return fputil::set_overflow<Float128, void>();

  auto [y_root, rem] =
      hypotf128_integer_internal::isqrt_u256(aligned.sum, aligned.root_msb);

  bool round_bit = (static_cast<uint64_t>(y_root) & 1ULL) != 0;
  bool rem_nonzero = aligned.sticky_bits || (rem != 0);
  uint64_t out_exp = aligned.out_exp;

  if (y_root >= ONE) {
    y_root -= ONE;
    if (out_exp == 0)
      out_exp = 1;
  }

#ifndef LIBC_MATH_HAS_NO_EXCEPT
  if (LIBC_UNLIKELY(!cpp::is_constant_evaluated() && out_exp == 0 &&
                    (round_bit || rem_nonzero))) {
    bool underflow = true;
    // IEEE 754 after-rounding tininess at min_normal = 2^-16382 = 2^113 *
    // 2^-16495:
    // When out_exp == 0, both inputs are subnormal and y_root < 2^113, so
    //   hypot(a, b) = sqrt(sum) * 2^-16495 < 2^113 * 2^-16495 = min_normal,
    // where 1 unit of y_root equals 1 ULP (2^-16495) of the unbounded-exponent
    // binade [2^-16383, 2^-16382).
    // - If y_root <= 2^113 - 2, unbounded 113-bit rounding stays < min_normal.
    // - If y_root == 2^113 - 1, sum = 4 * (a_frac^2 + b_frac^2) = 0 (mod 4)
    //   while (2^113 - 1)^2 = 1 (mod 4), so rem >= 3 and sqrt(sum) crosses the
    //   midpoint 2^113 - 1/2 iff rem >= 2^113.
    if constexpr (fputil::UNDERFLOW_AFTER_ROUNDING) {
      if (y_root == (ONE - 1)) {
        bool above_mid = (rem >> 113) != 0;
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

  return fputil::round_from_bits<Float128>(static_cast<uint32_t>(out_exp),
                                           y_root >> 1, round_bit, rem_nonzero);
}

} // namespace integer_eval
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_HYPOTF128_INTEGER_EVAL_H
