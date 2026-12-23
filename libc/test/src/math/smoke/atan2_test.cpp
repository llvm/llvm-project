//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Smoke tests for atan2.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "hdr/math_macros.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/atan2_double_eval.h"
#include "src/__support/math/atan2_double_eval_fast.h"
#include "src/math/atan2.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"

LIBC_NOINLINE double atan2_double_eval(double y, double x) {
  return LIBC_NAMESPACE::math::double_eval::atan2(y, x);
}

LIBC_NOINLINE double atan2_double_eval_fast(double y, double x) {
  return LIBC_NAMESPACE::math::double_eval_fast::atan2(y, x);
}

LIBC_NOINLINE double atan2_double_eval_small(double y, double x) {
  return LIBC_NAMESPACE::math::double_eval_small::atan2(y, x);
}

class Atan2Test : public LIBC_NAMESPACE::testing::FPTest<double> {
public:
  void test_special_numbers(double (*func)(double, double)) {
    constexpr double PI = 0x1.921fb54442d18p+1;
    constexpr double PI_OVER_2 = 0x1.921fb54442d18p+0;
    constexpr double PI_OVER_4 = 0x1.921fb54442d18p-1;
    constexpr double THREE_PI_OVER_4 = 0x1.2d97c7f3321d2p+1;

    EXPECT_FP_EQ(PI, func(zero, neg_zero));
    EXPECT_FP_EQ(-PI, func(neg_zero, neg_zero));
    EXPECT_FP_EQ(PI, func(zero, neg_inf));
    EXPECT_FP_EQ(-PI, func(neg_zero, neg_inf));
    EXPECT_FP_EQ(PI_OVER_2, func(inf, zero));
    EXPECT_FP_EQ(PI_OVER_2, func(inf, neg_zero));
    EXPECT_FP_EQ(-PI_OVER_2, func(neg_inf, zero));
    EXPECT_FP_EQ(-PI_OVER_2, func(neg_inf, neg_zero));
    EXPECT_FP_EQ(PI_OVER_4, func(inf, inf));
    EXPECT_FP_EQ(-PI_OVER_4, func(neg_inf, inf));
    EXPECT_FP_EQ(THREE_PI_OVER_4, func(inf, neg_inf));
    EXPECT_FP_EQ(-THREE_PI_OVER_4, func(neg_inf, neg_inf));

    EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN, sNaN), FE_INVALID);
    EXPECT_MATH_ERRNO(0);
    EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN, 1.0), FE_INVALID);
    EXPECT_MATH_ERRNO(0);
    EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(1.0, sNaN), FE_INVALID);
    EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_ALL_ROUNDING(aNaN, func(aNaN, zero));
    EXPECT_FP_EQ_ALL_ROUNDING(aNaN, func(1.0, aNaN));
    EXPECT_FP_EQ_ALL_ROUNDING(0.0, func(zero, zero));
    EXPECT_FP_EQ_ALL_ROUNDING(-0.0, func(neg_zero, zero));
    EXPECT_FP_EQ_ALL_ROUNDING(0.0, func(1.0, inf));
    EXPECT_FP_EQ_ALL_ROUNDING(-0.0, func(-1.0, inf));
  }

#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  void test_hard_to_round(double (*func)(double, double)) {
    // 205-bit small-ratio worst case (Tier 3 Frac256):
    EXPECT_FP_EQ_ALL_ROUNDING(
        0x1.7ffffffffffffp-51, 0x1.7ffffffffffffp-51, 0x1.7fffffffffffep-51,
        0x1.7fffffffffffep-51,
        func(0x1.8000000000003p-51, 0x1.0000000000003p+0));

    // Main-range hard-to-round pair:
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.fc9495294a41fp-2, 0x1.fc9495294a41fp-2,
                              0x1.fc9495294a41ep-2, 0x1.fc9495294a41ep-2,
                              func(0x1.0853408534085p-2, 0x1.e7b54166c6126p-2));

    // Exact quotient in small-ratio range (exp_diff = 106):
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.0p-106, 0x1.0p-106, 0x1.fffffffffffffp-107,
                              0x1.fffffffffffffp-107, func(0x1.0p-106, 1.0));

    // Tininess boundary at 2^-1022 (exact power of 2 and just below):
    EXPECT_FP_EQ_ALL_ROUNDING(min_normal, min_normal, max_denormal,
                              max_denormal, func(0x1.0p-500, 0x1.0p+522));
    EXPECT_FP_EQ_ALL_ROUNDING(max_denormal, min_normal, max_denormal,
                              max_denormal,
                              func(0x1.fffffffffffffp-501, 0x1.0p+522));

    // After-rounding tininess when subnormal rounding carries to +-min_normal
    // while 53-bit unbounded rounding stays at +-0x1.fffffffffffffp-1023:
    //   y / x = +-0x1.fffffffffffffp-1023, |atan(y / x)| < |y / x|.
    // Must raise FE_UNDERFLOW | FE_INEXACT and set errno = ERANGE even though
    // the rounded double result is +-min_normal.
    {
      LIBC_NAMESPACE::fputil::testing::ForceRoundingMode rounding(
          LIBC_NAMESPACE::fputil::testing::RoundingMode::Upward);
      if (rounding.success) {
        EXPECT_FP_EQ_WITH_EXCEPTION(min_normal,
                                    func(0x1.fffffffffffffp-962, 0x1.0p+61),
                                    FE_UNDERFLOW | FE_INEXACT);
        EXPECT_MATH_ERRNO(ERANGE);
      }
    }
    {
      LIBC_NAMESPACE::fputil::testing::ForceRoundingMode rounding(
          LIBC_NAMESPACE::fputil::testing::RoundingMode::Downward);
      if (rounding.success) {
        EXPECT_FP_EQ_WITH_EXCEPTION(-min_normal,
                                    func(-0x1.fffffffffffffp-962, 0x1.0p+61),
                                    FE_UNDERFLOW | FE_INEXACT);
        EXPECT_MATH_ERRNO(ERANGE);
      }
    }

    // Exact min_subnormal / 2 midpoint (atan(r) < r rounds to 0 in RN):
    EXPECT_FP_EQ_ALL_ROUNDING(zero, min_denormal, zero, zero,
                              func(0x1.0p-500, 0x1.0p+575));

    // Exact 1.5 * min_subnormal subnormal midpoint:
    //   y / x = +-1.5 * min_subnormal, |atan(y / x)| < 1.5 * min_subnormal,
    // so RN rounds to +-min_subnormal rather than +-2 * min_subnormal.
    constexpr double THREE_MIN_SUBNORMAL = 0x0.0000000000003p-1022;
    constexpr double TWO_MIN_SUBNORMAL = 0x0.0000000000002p-1022;
    EXPECT_FP_EQ_ALL_ROUNDING(min_denormal, TWO_MIN_SUBNORMAL, min_denormal,
                              min_denormal, func(THREE_MIN_SUBNORMAL, 2.0));
    EXPECT_FP_EQ_ALL_ROUNDING(-min_denormal, -min_denormal, -TWO_MIN_SUBNORMAL,
                              -min_denormal, func(-THREE_MIN_SUBNORMAL, 2.0));
    EXPECT_FP_EQ_WITH_EXCEPTION(min_denormal, func(THREE_MIN_SUBNORMAL, 2.0),
                                FE_UNDERFLOW | FE_INEXACT);
    EXPECT_MATH_ERRNO(ERANGE);
    EXPECT_FP_EQ_WITH_EXCEPTION(-min_denormal, func(-THREE_MIN_SUBNORMAL, 2.0),
                                FE_UNDERFLOW | FE_INEXACT);
    EXPECT_MATH_ERRNO(ERANGE);

    // Regression against spurious FE_UNDERFLOW on small-exponent normal ratios:
    EXPECT_FP_EQ_ALL_ROUNDING(
        -0x1.f309d521b4281p-53, -0x1.f309d521b428p-53, -0x1.f309d521b4281p-53,
        -0x1.f309d521b428p-53,
        func(-0x1.80c546cceff09p-970, 0x1.8ac3a9d80d4e5p-918));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
    if (math_errhandling & MATH_ERREXCEPT) {
      LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
      EXPECT_FP_EQ(-0x1.f309d521b4281p-53,
                   func(-0x1.80c546cceff09p-970, 0x1.8ac3a9d80d4e5p-918));
      EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(FE_ALL_EXCEPT), FE_INEXACT);
    }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
  }
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY

#ifdef LIBC_TEST_FTZ_DAZ
  void test_ftz(double (*func)(double, double)) {
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::FTZ);

    EXPECT_FP_EQ(0x1.921fb54442d18p-1, func(min_denormal, min_denormal));
    EXPECT_FP_EQ(0x1.0000000000001p-52, func(min_denormal, max_denormal));
    EXPECT_FP_EQ(0x1.921fb54442d17p0, func(max_denormal, min_denormal));
    EXPECT_FP_EQ(0x1.921fb54442d18p-1, func(max_denormal, max_denormal));
    // Regression: small normal operands whose reduced residual y - k * x
    // would be subnormal if not normalized before the hot path:
    EXPECT_FP_EQ(0x1.921fb54442cd9p-1,
                 func(0x1.0p-1007, 0x1.000000000003fp-1007));
  }

  void test_daz(double (*func)(double, double)) {
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::DAZ);

    EXPECT_FP_EQ(0.0, func(min_denormal, min_denormal));
    EXPECT_FP_EQ(0.0, func(min_denormal, max_denormal));
    EXPECT_FP_EQ(0.0, func(max_denormal, min_denormal));
    EXPECT_FP_EQ(0.0, func(max_denormal, max_denormal));
  }

  void test_ftzdaz(double (*func)(double, double)) {
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::FTZ |
                                               LIBC_NAMESPACE::testing::DAZ);

    EXPECT_FP_EQ(0.0, func(min_denormal, min_denormal));
    EXPECT_FP_EQ(0.0, func(min_denormal, max_denormal));
    EXPECT_FP_EQ(0.0, func(max_denormal, min_denormal));
    EXPECT_FP_EQ(0.0, func(max_denormal, max_denormal));
    EXPECT_FP_EQ(0x1.921fb54442cd9p-1,
                 func(0x1.0p-1007, 0x1.000000000003fp-1007));
  }
#endif // LIBC_TEST_FTZ_DAZ
};

#define LIST_ATAN2_TESTS(suffix, func)                                         \
  using LlvmLibcAtan2Test##suffix = Atan2Test;                                 \
  TEST_F(LlvmLibcAtan2Test##suffix, SpecialNumbers) {                          \
    test_special_numbers(&func);                                               \
  }                                                                            \
  static_assert(true, "Require semicolon.")

LIST_ATAN2_TESTS(Default, LIBC_NAMESPACE::atan2);
LIST_ATAN2_TESTS(DoubleEval, atan2_double_eval);
LIST_ATAN2_TESTS(DoubleEvalFast, atan2_double_eval_fast);
LIST_ATAN2_TESTS(DoubleEvalSmall, atan2_double_eval_small);

#if !defined(LIBC_MATH_HAS_SKIP_ACCURATE_PASS) &&                              \
    !defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY)
TEST_F(LlvmLibcAtan2TestDefault, HardToRound) {
  test_hard_to_round(&LIBC_NAMESPACE::atan2);
}
#endif // !LIBC_MATH_HAS_SKIP_ACCURATE_PASS &&
       // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY

#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
TEST_F(LlvmLibcAtan2TestDoubleEval, HardToRound) {
  test_hard_to_round(&atan2_double_eval);
}
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY

#ifdef LIBC_TEST_FTZ_DAZ
TEST_F(LlvmLibcAtan2TestDefault, FTZMode) { test_ftz(&LIBC_NAMESPACE::atan2); }
TEST_F(LlvmLibcAtan2TestDefault, DAZMode) { test_daz(&LIBC_NAMESPACE::atan2); }
TEST_F(LlvmLibcAtan2TestDefault, FTZDAZMode) {
  test_ftzdaz(&LIBC_NAMESPACE::atan2);
}
TEST_F(LlvmLibcAtan2TestDoubleEval, FTZMode) { test_ftz(&atan2_double_eval); }
TEST_F(LlvmLibcAtan2TestDoubleEval, DAZMode) { test_daz(&atan2_double_eval); }
TEST_F(LlvmLibcAtan2TestDoubleEval, FTZDAZMode) {
  test_ftzdaz(&atan2_double_eval);
}
TEST_F(LlvmLibcAtan2TestDoubleEvalFast, FTZMode) {
  test_ftz(&atan2_double_eval_fast);
}
TEST_F(LlvmLibcAtan2TestDoubleEvalFast, DAZMode) {
  test_daz(&atan2_double_eval_fast);
}
TEST_F(LlvmLibcAtan2TestDoubleEvalFast, FTZDAZMode) {
  test_ftzdaz(&atan2_double_eval_fast);
}
TEST_F(LlvmLibcAtan2TestDoubleEvalSmall, FTZMode) {
  test_ftz(&atan2_double_eval_small);
}
TEST_F(LlvmLibcAtan2TestDoubleEvalSmall, DAZMode) {
  test_daz(&atan2_double_eval_small);
}
TEST_F(LlvmLibcAtan2TestDoubleEvalSmall, FTZDAZMode) {
  test_ftzdaz(&atan2_double_eval_small);
}
#endif // LIBC_TEST_FTZ_DAZ
