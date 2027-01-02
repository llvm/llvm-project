//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Smoke tests for pow.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "hdr/math_macros.h"
#include "hdr/stdint_proxy.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/macros/properties/architectures.h"
#include "src/__support/math/pow_double_eval.h"
#include "src/__support/math/pow_double_eval_fast.h"
#include "src/math/pow.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/RoundingModeUtils.h"
#include "test/UnitTest/Test.h"

#ifdef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
#define TOLERANCE 1
#else
#define TOLERANCE 0
#endif // LIBC_MATH_HAS_SKIP_ACCURATE_PASS

using LIBC_NAMESPACE::fputil::testing::ForceRoundingMode;
using LIBC_NAMESPACE::fputil::testing::RoundingMode;

LIBC_NOINLINE double pow_double_eval(double x, double y) {
  return LIBC_NAMESPACE::math::double_eval::pow(x, y);
}

LIBC_NOINLINE double pow_double_eval_fast(double x, double y) {
  return LIBC_NAMESPACE::math::double_eval_fast::pow(x, y);
}

LIBC_NOINLINE double pow_double_eval_small(double x, double y) {
  return LIBC_NAMESPACE::math::double_eval_small::pow(x, y);
}

class PowTest : public LIBC_NAMESPACE::testing::FPTest<double> {
public:
  void test_special_numbers(double (*func)(double, double), int tolerance = 0) {
    constexpr double NEG_ODD_INTEGER = -3.0;
    constexpr double NEG_EVEN_INTEGER = -6.0;
    constexpr double NEG_NON_INTEGER = -1.1;
    constexpr double POS_ODD_INTEGER = 5.0;
    constexpr double POS_EVEN_INTEGER = 8.0;
    constexpr double POS_NON_INTEGER = 1.1;
    constexpr double ONE_HALF = 0.5;

    for (int i = 0; i < N_ROUNDING_MODES; ++i) {
      ForceRoundingMode __r(ROUNDING_MODES[i]);
      if (!__r.success)
        continue;

      const double neg_sNaN = LIBC_NAMESPACE::testing::opaque(
          FPBits(FPBits::signaling_nan().uintval() | FPBits::SIGN_MASK)
              .get_val());

      // pow( +-sNaN, exponent )
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN, sNaN), FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(neg_sNaN, neg_sNaN), FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(neg_sNaN, POS_EVEN_INTEGER),
                                  FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(2.0, neg_sNaN), FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN, NEG_ODD_INTEGER),
                                  FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN, NEG_EVEN_INTEGER),
                                  FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN, POS_ODD_INTEGER),
                                  FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN, POS_EVEN_INTEGER),
                                  FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN, ONE_HALF), FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN, inf), FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN, neg_inf), FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN, aNaN), FE_INVALID);
#ifndef LIBC_TARGET_ARCH_IS_NVPTX
      // TODO: Re-enable once NVPTX lowering of llvm.fabs preserves signaling
      // NaNs instead of canonicalizing them to quiet NaNs.
      // https://github.com/llvm/llvm-project/issues/99706
      // https://github.com/llvm/llvm-project/pull/219089
      // https://github.com/llvm/llvm-project/pull/231595
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(neg_sNaN, zero), FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(1.0, neg_sNaN), FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN, zero), FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN, neg_zero), FE_INVALID);
#endif // !LIBC_TARGET_ARCH_IS_NVPTX

      // pow( 0.0, exponent )
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(zero, sNaN), FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(inf, func(zero, NEG_ODD_INTEGER),
                                  FE_DIVBYZERO);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(inf, func(zero, NEG_EVEN_INTEGER),
                                  FE_DIVBYZERO);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(inf, func(zero, NEG_NON_INTEGER),
                                  FE_DIVBYZERO);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(inf, func(zero, -0x1.0p64), FE_DIVBYZERO);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ(zero, func(zero, POS_ODD_INTEGER));
      EXPECT_FP_EQ(zero, func(zero, POS_EVEN_INTEGER));
      EXPECT_FP_EQ(zero, func(zero, POS_NON_INTEGER));
      EXPECT_FP_EQ(zero, func(zero, ONE_HALF));
      EXPECT_FP_EQ(1.0, func(zero, zero));
      EXPECT_FP_EQ(1.0, func(zero, neg_zero));
      EXPECT_FP_EQ(0.0, func(zero, inf));
      EXPECT_FP_EQ(inf, func(zero, neg_inf));
      EXPECT_FP_IS_NAN(func(zero, aNaN));

      // pow( -0.0, exponent )
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(neg_zero, sNaN), FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(neg_inf, func(neg_zero, NEG_ODD_INTEGER),
                                  FE_DIVBYZERO);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(inf, func(neg_zero, NEG_EVEN_INTEGER),
                                  FE_DIVBYZERO);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(inf, func(neg_zero, NEG_NON_INTEGER),
                                  FE_DIVBYZERO);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(inf, func(neg_zero, -0x1.0p64), FE_DIVBYZERO);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ(neg_zero, func(neg_zero, POS_ODD_INTEGER));
      EXPECT_FP_EQ(zero, func(neg_zero, POS_EVEN_INTEGER));
      EXPECT_FP_EQ(zero, func(neg_zero, POS_NON_INTEGER));
      EXPECT_FP_EQ(zero, func(neg_zero, ONE_HALF));
      EXPECT_FP_EQ(1.0, func(neg_zero, zero));
      EXPECT_FP_EQ(1.0, func(neg_zero, neg_zero));
      EXPECT_FP_EQ(0.0, func(neg_zero, inf));
      EXPECT_FP_EQ(inf, func(neg_zero, neg_inf));
      EXPECT_FP_IS_NAN(func(neg_zero, aNaN));

      // pow( 1.0, exponent )
#ifndef LIBC_TARGET_ARCH_IS_NVPTX
      // TODO: Re-enable once NVPTX lowering of llvm.fabs preserves signaling
      // NaNs (see issues/99706, pull/219089, pull/231595).
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(1.0, sNaN), FE_INVALID);
#endif // !LIBC_TARGET_ARCH_IS_NVPTX
      EXPECT_FP_EQ(1.0, func(1.0, zero));
      EXPECT_FP_EQ(1.0, func(1.0, neg_zero));
      EXPECT_FP_EQ(1.0, func(1.0, 1.0));
      EXPECT_FP_EQ(1.0, func(1.0, -1.0));
      EXPECT_FP_EQ(1.0, func(1.0, NEG_ODD_INTEGER));
      EXPECT_FP_EQ(1.0, func(1.0, NEG_EVEN_INTEGER));
      EXPECT_FP_EQ(1.0, func(1.0, NEG_NON_INTEGER));
      EXPECT_FP_EQ(1.0, func(1.0, POS_ODD_INTEGER));
      EXPECT_FP_EQ(1.0, func(1.0, POS_EVEN_INTEGER));
      EXPECT_FP_EQ(1.0, func(1.0, POS_NON_INTEGER));
      EXPECT_FP_EQ(1.0, func(1.0, inf));
      EXPECT_FP_EQ(1.0, func(1.0, neg_inf));
      EXPECT_FP_EQ(1.0, func(1.0, aNaN));

      // pow( -1.0, exponent )
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(-1.0, sNaN), FE_INVALID);
      EXPECT_FP_EQ(1.0, func(-1.0, zero));
      EXPECT_FP_EQ(1.0, func(-1.0, neg_zero));
      EXPECT_FP_EQ(-1.0, func(-1.0, 1.0));
      EXPECT_FP_EQ(-1.0, func(-1.0, -1.0));
      EXPECT_FP_EQ(-1.0, func(-1.0, NEG_ODD_INTEGER));
      EXPECT_FP_EQ(1.0, func(-1.0, NEG_EVEN_INTEGER));
      EXPECT_FP_IS_NAN_WITH_EXCEPTION(func(-1.0, NEG_NON_INTEGER), FE_INVALID);
      EXPECT_FP_EQ(-1.0, func(-1.0, POS_ODD_INTEGER));
      EXPECT_FP_EQ(1.0, func(-1.0, POS_EVEN_INTEGER));
      EXPECT_FP_IS_NAN_WITH_EXCEPTION(func(-1.0, POS_NON_INTEGER), FE_INVALID);
      EXPECT_FP_EQ(1.0, func(-1.0, inf));
      EXPECT_FP_EQ(1.0, func(-1.0, neg_inf));
      EXPECT_FP_IS_NAN(func(-1.0, aNaN));

      // pow( inf, exponent )
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(inf, sNaN), FE_INVALID);
      EXPECT_FP_EQ(1.0, func(inf, zero));
      EXPECT_FP_EQ(1.0, func(inf, neg_zero));
      EXPECT_FP_EQ(inf, func(inf, 1.0));
      EXPECT_FP_EQ(zero, func(inf, -1.0));
      EXPECT_FP_EQ(zero, func(inf, NEG_ODD_INTEGER));
      EXPECT_FP_EQ(zero, func(inf, NEG_EVEN_INTEGER));
      EXPECT_FP_EQ(zero, func(inf, NEG_NON_INTEGER));
      EXPECT_FP_EQ(inf, func(inf, POS_ODD_INTEGER));
      EXPECT_FP_EQ(inf, func(inf, POS_EVEN_INTEGER));
      EXPECT_FP_EQ(inf, func(inf, POS_NON_INTEGER));
      EXPECT_FP_EQ(inf, func(inf, ONE_HALF));
      EXPECT_FP_EQ(inf, func(inf, inf));
      EXPECT_FP_EQ(zero, func(inf, neg_inf));
      EXPECT_FP_IS_NAN(func(inf, aNaN));

      // pow( -inf, exponent )
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(neg_inf, sNaN), FE_INVALID);
      EXPECT_FP_EQ(1.0, func(neg_inf, zero));
      EXPECT_FP_EQ(1.0, func(neg_inf, neg_zero));
      EXPECT_FP_EQ(neg_inf, func(neg_inf, 1.0));
      EXPECT_FP_EQ(neg_zero, func(neg_inf, -1.0));
      EXPECT_FP_EQ(neg_zero, func(neg_inf, NEG_ODD_INTEGER));
      EXPECT_FP_EQ(zero, func(neg_inf, NEG_EVEN_INTEGER));
      EXPECT_FP_EQ(zero, func(neg_inf, NEG_NON_INTEGER));
      EXPECT_FP_EQ(neg_inf, func(neg_inf, POS_ODD_INTEGER));
      EXPECT_FP_EQ(inf, func(neg_inf, POS_EVEN_INTEGER));
      EXPECT_FP_EQ(inf, func(neg_inf, POS_NON_INTEGER));
      EXPECT_FP_EQ(inf, func(neg_inf, ONE_HALF));
      EXPECT_FP_EQ(inf, func(neg_inf, inf));
      EXPECT_FP_EQ(zero, func(neg_inf, neg_inf));
      EXPECT_FP_IS_NAN(func(neg_inf, aNaN));

      // pow( aNaN, exponent )
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(aNaN, sNaN), FE_INVALID);
      EXPECT_FP_EQ(1.0, func(aNaN, zero));
      EXPECT_FP_EQ(1.0, func(aNaN, neg_zero));
      EXPECT_FP_IS_NAN(func(aNaN, 1.0));
      EXPECT_FP_IS_NAN(func(aNaN, -1.0));
      EXPECT_FP_IS_NAN(func(aNaN, NEG_ODD_INTEGER));
      EXPECT_FP_IS_NAN(func(aNaN, NEG_EVEN_INTEGER));
      EXPECT_FP_IS_NAN(func(aNaN, NEG_NON_INTEGER));
      EXPECT_FP_IS_NAN(func(aNaN, POS_ODD_INTEGER));
      EXPECT_FP_IS_NAN(func(aNaN, POS_EVEN_INTEGER));
      EXPECT_FP_IS_NAN(func(aNaN, POS_NON_INTEGER));
      EXPECT_FP_IS_NAN(func(aNaN, inf));
      EXPECT_FP_IS_NAN(func(aNaN, neg_inf));
      EXPECT_FP_IS_NAN(func(aNaN, aNaN));

      // pow( base, inf )
      EXPECT_FP_EQ(zero, func(0.1, inf));
      EXPECT_FP_EQ(zero, func(-0.1, inf));
      EXPECT_FP_EQ(inf, func(1.1, inf));
      EXPECT_FP_EQ(inf, func(-1.1, inf));

      // pow( base, -inf )
      EXPECT_FP_EQ(inf, func(0.1, neg_inf));
      EXPECT_FP_EQ(inf, func(-0.1, neg_inf));
      EXPECT_FP_EQ(zero, func(1.1, neg_inf));
      EXPECT_FP_EQ(zero, func(-1.1, neg_inf));

      // Exact powers of 2 and 10:
      EXPECT_FP_EQ(1.0, func(10.0, 0.0));
      if (tolerance == 0 || ROUNDING_MODES[i] == RoundingMode::Nearest) {
        EXPECT_FP_EQ(0x1.0p15, func(2.0, 15.0));
        EXPECT_FP_EQ(0x1.0p126, func(2.0, 126.0));
        EXPECT_FP_EQ(0x1.0p-45, func(2.0, -45.0));
        EXPECT_FP_EQ(0x1.0p-126, func(2.0, -126.0));
        EXPECT_FP_EQ(0x1.0p-149, func(2.0, -149.0));
        EXPECT_FP_EQ(10.0, func(10.0, 1.0));
        EXPECT_FP_EQ(100.0, func(10.0, 2.0));
        EXPECT_FP_EQ(1000.0, func(10.0, 3.0));
        EXPECT_FP_EQ(10000.0, func(10.0, 4.0));
        EXPECT_FP_EQ(100000.0, func(10.0, 5.0));
        EXPECT_FP_EQ(1000000.0, func(10.0, 6.0));
        EXPECT_FP_EQ(10000000.0, func(10.0, 7.0));
        EXPECT_FP_EQ(100000000.0, func(10.0, 8.0));
        EXPECT_FP_EQ(1000000000.0, func(10.0, 9.0));
        EXPECT_FP_EQ(10000000000.0, func(10.0, 10.0));
      } else {
        auto check_close = [tolerance](double act, double exp) {
          uint64_t a = FPBits(act).uintval();
          uint64_t e = FPBits(exp).uintval();
          EXPECT_LE(a >= e ? a - e : e - a, static_cast<uint64_t>(tolerance));
        };
        check_close(func(2.0, 15.0), 0x1.0p15);
        check_close(func(2.0, 126.0), 0x1.0p126);
        check_close(func(2.0, -45.0), 0x1.0p-45);
        check_close(func(2.0, -126.0), 0x1.0p-126);
        check_close(func(2.0, -149.0), 0x1.0p-149);
        check_close(func(10.0, 1.0), 10.0);
        check_close(func(10.0, 2.0), 100.0);
        check_close(func(10.0, 3.0), 1000.0);
        check_close(func(10.0, 4.0), 10000.0);
        check_close(func(10.0, 5.0), 100000.0);
        check_close(func(10.0, 6.0), 1000000.0);
        check_close(func(10.0, 7.0), 10000000.0);
        check_close(func(10.0, 8.0), 100000000.0);
        check_close(func(10.0, 9.0), 1000000000.0);
        check_close(func(10.0, 10.0), 10000000000.0);
      }

      // Overflow / Underflow:
      double expected_pos_ovf = (ROUNDING_MODES[i] == RoundingMode::Downward ||
                                 ROUNDING_MODES[i] == RoundingMode::TowardZero)
                                    ? max_normal
                                    : inf;
      double expected_neg_ovf = (ROUNDING_MODES[i] == RoundingMode::Upward ||
                                 ROUNDING_MODES[i] == RoundingMode::TowardZero)
                                    ? neg_max_normal
                                    : neg_inf;
      double expected_pos_udf =
          (ROUNDING_MODES[i] == RoundingMode::Upward) ? min_denormal : zero;
      double expected_neg_udf = (ROUNDING_MODES[i] == RoundingMode::Downward)
                                    ? -min_denormal
                                    : neg_zero;

      // Fast-path extreme-exponent early returns (|y * log2(|x|)| ~ 3268.0, odd
      // integer y = +-2001):
      EXPECT_FP_EQ_WITH_EXCEPTION(expected_pos_ovf, func(3.1, 2001.0),
                                  FE_OVERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(expected_neg_ovf, func(-3.1, 2001.0),
                                  FE_OVERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(expected_pos_udf, func(3.1, -2001.0),
                                  FE_UNDERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(expected_neg_udf, func(-3.1, -2001.0),
                                  FE_UNDERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);

      // Special-input power-of-2^(+-2^n) shortcut (4^512 = 2^1024, 4^-538 =
      // 2^-1076):
      EXPECT_FP_EQ_WITH_EXCEPTION(expected_pos_ovf, func(4.0, 512.0),
                                  FE_OVERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(expected_pos_udf, func(4.0, -538.0),
                                  FE_UNDERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);

      // Fast-path hi >= 1024 overflow when Ziv's test passes (y * log2(|x|) ~
      // 1024.55 in (1024, 1025), odd integer y = 667):
      EXPECT_FP_EQ_WITH_EXCEPTION(expected_pos_ovf, func(2.9, 667.0),
                                  FE_OVERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(expected_neg_ovf, func(-2.9, 667.0),
                                  FE_OVERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);

      // 128-bit accurate-pass overflow: y * log2(|x|) ~ 1024.66 near an exact
      // 53-bit significand boundary fails Ziv's test in directed rounding (odd
      // integer y = 1119):
      EXPECT_FP_EQ_WITH_EXCEPTION(expected_pos_ovf,
                                  func(0x1.e2efc8289032dp+0, 0x1.17cp+10),
                                  FE_OVERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(expected_neg_ovf,
                                  func(-0x1.e2efc8289032dp+0, 0x1.17cp+10),
                                  FE_OVERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);

      // Fast-path subnormal (pow_denorm) underflow (y * log2(|x|) ~ -1075.91 in
      // (-1076, -1075), odd integer y = 1357):
      EXPECT_FP_EQ_WITH_EXCEPTION(expected_pos_udf,
                                  func(0x1.27867770a2afep-1, 0x1.534p+10),
                                  FE_UNDERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(expected_neg_udf,
                                  func(-0x1.27867770a2afep-1, 0x1.534p+10),
                                  FE_UNDERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);

      // Extreme |y| >= Y_UPPER_BOUND overflow and underflow in
      // check_exceptional_cases:
      EXPECT_FP_EQ_WITH_EXCEPTION(expected_pos_ovf,
                                  func(max_normal, max_normal),
                                  FE_OVERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(expected_pos_udf,
                                  func(min_denormal, max_normal),
                                  FE_UNDERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);

      // Special-input y == 2.0 overflow and underflow:
      EXPECT_FP_EQ_WITH_EXCEPTION(expected_pos_ovf, func(max_normal, 2.0),
                                  FE_OVERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(expected_pos_ovf, func(0x1.0p512, 2.0),
                                  FE_OVERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(expected_pos_udf, func(min_normal, 2.0),
                                  FE_UNDERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(expected_pos_udf, func(0x1.0p-539, 2.0),
                                  FE_UNDERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);

      // Exact boundary inputs with y == 1.0 and exact subnormal squares with
      // y == 2.0 must not raise overflow/underflow or set ERANGE:
      auto check_exact_no_range_err = [&](double expected, double x, double y) {
        libc_errno = 0;
        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        EXPECT_FP_EQ(expected, func(x, y));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
        if (math_errhandling & MATH_ERREXCEPT) {
          constexpr int NON_INEXACT_EXCEPT =
              FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW;
          EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(NON_INEXACT_EXCEPT), 0);
        }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
        EXPECT_MATH_ERRNO(0);
      };
      check_exact_no_range_err(max_normal, max_normal, 1.0);
      check_exact_no_range_err(neg_max_normal, neg_max_normal, 1.0);
      check_exact_no_range_err(0x0.0000000000003p-1022, 0x0.0000000000003p-1022,
                               1.0);
      check_exact_no_range_err(0x1.0000000000001p-1022, 0x1.0000000000001p-1022,
                               1.0);
      check_exact_no_range_err(0x1.0p-1024, 0x1.0p-512, 2.0);
      check_exact_no_range_err(0x0.9p-1022, 0x1.8p-512, 2.0);
      check_exact_no_range_err(0x0.9p-1022, -0x1.8p-512, 2.0);
      check_exact_no_range_err(0x0.fe01p-1022, 0x1.fep-512, 2.0);
      check_exact_no_range_err(0x0.0000000000009p-1022, 0x1.8p-536, 2.0);

      // Negative large base with y == -1.0 must underflow without raising
      // spurious FE_OVERFLOW (e.g., from speculated subnormal normalization):
      {
        libc_errno = 0;
        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        double res = func(neg_max_normal, -1.0);
        EXPECT_FP_EQ((ROUNDING_MODES[i] == RoundingMode::Downward)
                         ? -0x0.4000000000001p-1022
                         : -0x0.4p-1022,
                     res);
#ifndef LIBC_MATH_HAS_NO_EXCEPT
        if (math_errhandling & MATH_ERREXCEPT) {
          constexpr int IEEE_EXCEPT = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW |
                                      FE_UNDERFLOW | FE_INEXACT;
          EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT),
                    FE_UNDERFLOW | FE_INEXACT);
        }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
        EXPECT_MATH_ERRNO(ERANGE);
      }

      if (tolerance == 0) {
        // Exact powers of 2 and 10: no exceptions (including FE_INEXACT) or
        // ERANGE.
        auto check_exact_no_except = [&](double expected, double x, double y) {
          libc_errno = 0;
          EXPECT_FP_EQ_WITH_EXCEPTION(expected, func(x, y), 0);
          EXPECT_MATH_ERRNO(0);
        };
        check_exact_no_except(8.0, 2.0, 3.0);
        check_exact_no_except(0x1.0p52, 2.0, 52.0);
        check_exact_no_except(0x1.0p1023, 2.0, 1023.0);
        check_exact_no_except(0x1.0p-1022, 2.0, -1022.0);
        check_exact_no_except(0x1.0p-1023, 2.0, -1023.0);
        check_exact_no_except(min_denormal, 2.0, -1074.0);
        check_exact_no_except(512.0, 8.0, 3.0);
        check_exact_no_except(0x1.0p-9, 8.0, -3.0);
        check_exact_no_except(min_denormal, 8.0, -358.0);
        check_exact_no_except(0x1.0p1022, 0x1.0p511, 2.0);
        check_exact_no_except(0x1.0p-1022, 0x1.0p-511, 2.0);
        check_exact_no_except(min_denormal, 0x1.0p-537, 2.0);
        check_exact_no_except(0x1.0p1022, 0x1.0p-1022, -1.0);
        check_exact_no_except(0x1.0p-1023, 0x1.0p1023, -1.0);
        check_exact_no_except(10.0, 10.0, 1.0);
        check_exact_no_except(1000.0, 10.0, 3.0);
        check_exact_no_except(0x1.0f0cf064dd592p+73, 10.0, 22.0);

        // Out-of-range or inexact boundaries around the exact fast paths:
        double expected_10_23 = (ROUNDING_MODES[i] == RoundingMode::Upward)
                                    ? 0x1.52d02c7e14af7p+76
                                    : 0x1.52d02c7e14af6p+76;
        EXPECT_FP_EQ_WITH_EXCEPTION(expected_10_23, func(10.0, 23.0),
                                    FE_INEXACT);
        EXPECT_FP_EQ_WITH_EXCEPTION(expected_pos_ovf, func(2.0, 1024.0),
                                    FE_OVERFLOW | FE_INEXACT);
        EXPECT_MATH_ERRNO(ERANGE);
        EXPECT_FP_EQ_WITH_EXCEPTION(expected_pos_ovf, func(8.0, 342.0),
                                    FE_OVERFLOW | FE_INEXACT);
        EXPECT_MATH_ERRNO(ERANGE);
        EXPECT_FP_EQ_WITH_EXCEPTION(expected_pos_udf, func(2.0, -1075.0),
                                    FE_UNDERFLOW | FE_INEXACT);
        EXPECT_MATH_ERRNO(ERANGE);
        EXPECT_FP_EQ_WITH_EXCEPTION(expected_pos_udf, func(8.0, -359.0),
                                    FE_UNDERFLOW | FE_INEXACT);
        EXPECT_MATH_ERRNO(ERANGE);
        EXPECT_FP_EQ(-8.0, func(-2.0, 3.0));
        EXPECT_FP_EQ(-512.0, func(-8.0, 3.0));
        EXPECT_FP_EQ(9.0, func(3.0, 2.0));
        EXPECT_FP_EQ(2.25, func(1.5, 2.0));

        // Exact subnormal squares: no exceptions (including FE_INEXACT) or
        // ERANGE.
        libc_errno = 0;
        EXPECT_FP_EQ_WITH_EXCEPTION(0x1.0p-1024, func(0x1.0p-512, 2.0), 0);
        EXPECT_MATH_ERRNO(0);
        EXPECT_FP_EQ_WITH_EXCEPTION(0x0.9p-1022, func(0x1.8p-512, 2.0), 0);
        EXPECT_MATH_ERRNO(0);
        // Inexact subnormal square: signals underflow and ERANGE.
        // (2^-512 + 2^-564)^2 = 2^-1024 + 2^-1075 + 2^-1128 (> halfway).
        double expected_sq_sub = (ROUNDING_MODES[i] == RoundingMode::Nearest ||
                                  ROUNDING_MODES[i] == RoundingMode::Upward)
                                     ? 0x0.4000000000001p-1022
                                     : 0x0.4000000000000p-1022;
        EXPECT_FP_EQ_WITH_EXCEPTION(expected_sq_sub,
                                    func(0x1.0000000000001p-512, 2.0),
                                    FE_UNDERFLOW | FE_INEXACT);
        EXPECT_MATH_ERRNO(ERANGE);

        // Underflow boundary at -min_normal: exact value is in
        // (-2^-1022, -2^-1022 * (1 - 2^-54)), which rounds to -min_normal in
        // FE_TONEAREST (underflows only in BEFORE_ROUNDING mode).
        if (ROUNDING_MODES[i] == RoundingMode::Nearest) {
#ifndef LIBC_MATH_HAS_NO_EXCEPT
          constexpr int IEEE_EXCEPT = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW |
                                      FE_UNDERFLOW | FE_INEXACT;
          int expected_exc = LIBC_NAMESPACE::fputil::UNDERFLOW_AFTER_ROUNDING
                                 ? FE_INEXACT
                                 : (FE_UNDERFLOW | FE_INEXACT);
#endif // !LIBC_MATH_HAS_NO_EXCEPT
          libc_errno = 0;
          LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
          EXPECT_FP_EQ(-min_normal, func(-0x1.10a688680a753p-93, 11.0));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
          if (math_errhandling & MATH_ERREXCEPT) {
            EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT),
                      expected_exc);
          }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
          EXPECT_MATH_ERRNO(
              LIBC_NAMESPACE::fputil::UNDERFLOW_AFTER_ROUNDING ? 0 : ERANGE);
        }
        // Accurate-pass (128-bit and 256-bit) subnormal underflow: y *
        // log2(|x|) ~ -1075 - 2^-53.9 right below the 2^-1075 halfway boundary
        // fails Ziv's test in pow_denorm under FE_TONEAREST (odd integer y =
        // 32845):
        EXPECT_FP_EQ_WITH_EXCEPTION(expected_pos_udf,
                                    func(0x1.f483ee2af72acp-1, 0x1.009ap+15),
                                    FE_UNDERFLOW | FE_INEXACT);
        EXPECT_MATH_ERRNO(ERANGE);
        EXPECT_FP_EQ_WITH_EXCEPTION(expected_neg_udf,
                                    func(-0x1.f483ee2af72acp-1, 0x1.009ap+15),
                                    FE_UNDERFLOW | FE_INEXACT);
        EXPECT_MATH_ERRNO(ERANGE);

        // Regression cases where |y_scaled * log2(x)| in [0.5 - 2^-32, 0.5)
        // rounds to |k| = 1 due to the ROUND_BIAS tie-break offset:
        double expected_hm_pos = (ROUNDING_MODES[i] == RoundingMode::Upward)
                                     ? 0x1.00b1afa5ab1a1p0
                                     : 0x1.00b1afa5ab1ap0;
        double expected_hm_neg = (ROUNDING_MODES[i] == RoundingMode::Upward)
                                     ? 0x1.fe9d96b2a39f8p-1
                                     : 0x1.fe9d96b2a39f7p-1;
        EXPECT_FP_EQ(expected_hm_pos,
                     func(0x1.4cccccccccccfp+0, 0x1.522aa83fe58f3p-7));
        EXPECT_FP_EQ(expected_hm_neg,
                     func(0x1.4cccccccccccfp+0, -0x1.522aa83fe58f3p-7));

        // Power-of-2 bases where double(e_x * y) rounds to an integer in
        // [-1074, -1022] while exact e_x * y is not an integer:
        double expected_p1 = (ROUNDING_MODES[i] == RoundingMode::Downward ||
                              ROUNDING_MODES[i] == RoundingMode::TowardZero)
                                 ? 0x0.fffffffffff54p-1022
                                 : 0x0.fffffffffff55p-1022;
        EXPECT_FP_EQ_WITH_EXCEPTION(expected_p1,
                                    func(0x1.0p-1074, 0x1.e735dea121d8fp-1),
                                    FE_UNDERFLOW | FE_INEXACT);
        EXPECT_MATH_ERRNO(ERANGE);

        double expected_p2 = (ROUNDING_MODES[i] == RoundingMode::Upward)
                                 ? 0x1.00000000000cap-1022
                                 : 0x1.00000000000c9p-1022;
        EXPECT_FP_EQ(expected_p2, func(0x1.0p-1074, 0x1.e735dea121d8ep-1));

        double expected_p3 = (ROUNDING_MODES[i] == RoundingMode::Upward)
                                 ? 0x0.fffffffffffdfp-1022
                                 : 0x0.fffffffffffdep-1022;
        EXPECT_FP_EQ_WITH_EXCEPTION(expected_p3,
                                    func(0x1.0p-1021, 0x1.004030241b145p+0),
                                    FE_UNDERFLOW | FE_INEXACT);
        EXPECT_MATH_ERRNO(ERANGE);

        double expected_p4 = (ROUNDING_MODES[i] == RoundingMode::Upward)
                                 ? 0x0.400000000002dp-1022
                                 : 0x0.400000000002cp-1022;
        EXPECT_FP_EQ_WITH_EXCEPTION(expected_p4,
                                    func(8.0, -0x1.5555555555555p+8),
                                    FE_UNDERFLOW | FE_INEXACT);
        EXPECT_MATH_ERRNO(ERANGE);
      } else if (ROUNDING_MODES[i] == RoundingMode::Nearest) {
        auto check_close = [tolerance](double act, double exp) {
          uint64_t a = FPBits(act).uintval();
          uint64_t e = FPBits(exp).uintval();
          EXPECT_LE(a >= e ? a - e : e - a, static_cast<uint64_t>(tolerance));
        };
        check_close(func(0x1.0p-1074, 0x1.e735dea121d8fp-1),
                    0x0.fffffffffff55p-1022);
        check_close(func(0x1.0p-1074, 0x1.e735dea121d8ep-1),
                    0x1.00000000000c9p-1022);
        check_close(func(0x1.0p-1021, 0x1.004030241b145p+0),
                    0x0.fffffffffffdep-1022);
        check_close(func(8.0, -0x1.5555555555555p+8), 0x0.400000000002cp-1022);
      }
    }
  }

#ifndef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
  void test_hard_to_round(double (*func)(double, double)) {
    // Small |y * log2(x)| < 2^-54 (z_exp <= -55 shortcut in pow_accurate):
    EXPECT_FP_EQ_ALL_ROUNDING(1.0, 0x1.0000000000001p+0, 1.0, 1.0,
                              func(0x1.0000000000001p+0, 0x1.0p-20));
    EXPECT_FP_EQ_ALL_ROUNDING(1.0, 1.0, 0x1.fffffffffffffp-1,
                              0x1.fffffffffffffp-1,
                              func(0x1.fffffffffffffp-1, 0x1.0p-20));

    // Exact 54-bit halfway midpoint (is_exact_rounding_boundary: x^(3/2) =
    // 0x1.0006c65a241cb8p+5):
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.0006c65a241ccp+5, 0x1.0006c65a241ccp+5,
                              0x1.0006c65a241cbp+5, 0x1.0006c65a241cbp+5,
                              func(0x1.428fe0562p+3, 0x1.8p+0));

    // Near-1.0 bases exercising leading-zero normalization in log2_f128 and
    // log2_f256 (x < 1 and x > 1, distance < 2^-111 to midpoint):
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.d94ae07f3a803p-5, 0x1.d94ae07f3a804p-5,
                              0x1.d94ae07f3a803p-5, 0x1.d94ae07f3a803p-5,
                              func(0x1.ffe1ba8a18c71p-1, 0x1.81cp+13));
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.8baa43f9027dfp+17, 0x1.8baa43f9027e0p+17,
                              0x1.8baa43f9027dfp+17, 0x1.8baa43f9027dfp+17,
                              func(0x1.0070e1f54c396p+0, 0x1.bbcp+12));

    // CORE-MATH 256-bit worst cases (relative distance ~2^-116 to 2^-118 from
    // 54-bit rounding boundaries, including negative base with odd integer
    // y = 4025):
    EXPECT_FP_EQ_ALL_ROUNDING(
        0x1.0000000000001p+0, 0x1.0000000000001p+0, 1.0, 1.0,
        func(0x1.171436ab898ccp-796, -0x1.db3136be02ca6p-63));
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.7d646b1ee4f67p-302, 0x1.7d646b1ee4f68p-302,
                              0x1.7d646b1ee4f67p-302, 0x1.7d646b1ee4f67p-302,
                              func(0x1.c72ce7406b3cep-1, 0x1.bcp+10));
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.b10d94bb8fd99p+863, 0x1.b10d94bb8fd99p+863,
                              0x1.b10d94bb8fd98p+863, 0x1.b10d94bb8fd98p+863,
                              func(0x1.290eb7bcc6a0ep+0, 0x1.f72p+11));
    EXPECT_FP_EQ_ALL_ROUNDING(-0x1.b10d94bb8fd99p+863, -0x1.b10d94bb8fd98p+863,
                              -0x1.b10d94bb8fd99p+863, -0x1.b10d94bb8fd98p+863,
                              func(-0x1.290eb7bcc6a0ep+0, 0x1.f72p+11));
  }
#endif // !LIBC_MATH_HAS_SKIP_ACCURATE_PASS

  void test_subnormal_base(double (*func)(double, double)) {
    EXPECT_FP_EQ(0x1.0p825, func(0x1.0p-1024, -0x1.9c8p-1));
    EXPECT_FP_EQ(0x1.0p-512, func(0x1.0p-1024, 0.5));
    EXPECT_FP_EQ(0x1.0p512, func(0x1.0p-1024, -0.5));
  }

#ifdef LIBC_TEST_FTZ_DAZ
  void test_ftz(double (*func)(double, double)) {
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::FTZ);
    volatile double x = -min_denormal;
    volatile double y = 0.5;
    double res = func(x, y);
    EXPECT_FP_IS_NAN(res);
    volatile double two = 2.0;
    volatile double d = min_denormal;
    EXPECT_FP_EQ(1.0, func(two, d));
  }

  void test_daz(double (*func)(double, double)) {
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::DAZ);
    volatile double x = -min_denormal;
    volatile double y = 0.5;
    EXPECT_FP_EQ(0.0, func(x, y));
    volatile double two = 2.0;
    volatile double d = min_denormal;
    EXPECT_FP_EQ(1.0, func(two, d));
  }

  void test_ftzdaz(double (*func)(double, double)) {
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::FTZ |
                                               LIBC_NAMESPACE::testing::DAZ);
    volatile double x = -min_denormal;
    volatile double y = 0.5;
    EXPECT_FP_EQ(0.0, func(x, y));
    volatile double two = 2.0;
    volatile double d = min_denormal;
    EXPECT_FP_EQ(1.0, func(two, d));
  }
#endif // LIBC_TEST_FTZ_DAZ
};

#ifdef LIBC_TEST_FTZ_DAZ
#define LIST_POW_FTZ_DAZ_TESTS(suffix, func)                                   \
  TEST_F(LlvmLibcPowTest##suffix, FTZMode) { test_ftz(&func); }                \
  TEST_F(LlvmLibcPowTest##suffix, DAZMode) { test_daz(&func); }                \
  TEST_F(LlvmLibcPowTest##suffix, FTZDAZMode) { test_ftzdaz(&func); }
#else // !LIBC_TEST_FTZ_DAZ
#define LIST_POW_FTZ_DAZ_TESTS(suffix, func)
#endif // LIBC_TEST_FTZ_DAZ

#define LIST_POW_TESTS(suffix, func, tolerance)                                \
  using LlvmLibcPowTest##suffix = PowTest;                                     \
  TEST_F(LlvmLibcPowTest##suffix, SpecialNumbers) {                            \
    test_special_numbers(&func, tolerance);                                    \
  }                                                                            \
  TEST_F(LlvmLibcPowTest##suffix, SubnormalBase) {                             \
    test_subnormal_base(&func);                                                \
  }                                                                            \
  LIST_POW_FTZ_DAZ_TESTS(suffix, func)                                         \
  static_assert(true, "Require semicolon.")

LIST_POW_TESTS(Default, LIBC_NAMESPACE::pow, TOLERANCE);
LIST_POW_TESTS(DoubleEval, pow_double_eval, TOLERANCE);
LIST_POW_TESTS(DoubleEvalFast, pow_double_eval_fast, /*tolerance=*/1);
LIST_POW_TESTS(DoubleEvalSmall, pow_double_eval_small, /*tolerance=*/1);

#ifndef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
TEST_F(LlvmLibcPowTestDefault, HardToRound) {
  test_hard_to_round(&LIBC_NAMESPACE::pow);
}
TEST_F(LlvmLibcPowTestDoubleEval, HardToRound) {
  test_hard_to_round(&pow_double_eval);
}
#endif // !LIBC_MATH_HAS_SKIP_ACCURATE_PASS
