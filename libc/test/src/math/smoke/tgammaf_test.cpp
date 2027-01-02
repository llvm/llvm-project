//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Smoke test for the tgammaf function.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/math/tgammaf.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/RoundingModeUtils.h"
#include "test/UnitTest/Test.h"

using LlvmLibcTgammafTest = LIBC_NAMESPACE::testing::FPTest<float>;
using LIBC_NAMESPACE::fputil::testing::ForceRoundingMode;
using LIBC_NAMESPACE::fputil::testing::RoundingMode;

TEST_F(LlvmLibcTgammafTest, SpecialNumbers) {
  EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, LIBC_NAMESPACE::tgammaf(sNaN), FE_INVALID);
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ_ALL_ROUNDING(aNaN, LIBC_NAMESPACE::tgammaf(aNaN));
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ_ALL_ROUNDING(inf, LIBC_NAMESPACE::tgammaf(inf));
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, LIBC_NAMESPACE::tgammaf(neg_inf),
                              FE_INVALID);
  EXPECT_MATH_ERRNO(EDOM);

  EXPECT_FP_EQ_WITH_EXCEPTION(inf, LIBC_NAMESPACE::tgammaf(zero), FE_DIVBYZERO);
  EXPECT_MATH_ERRNO(ERANGE);

  EXPECT_FP_EQ_WITH_EXCEPTION(neg_inf, LIBC_NAMESPACE::tgammaf(neg_zero),
                              FE_DIVBYZERO);
  EXPECT_MATH_ERRNO(ERANGE);
}

TEST_F(LlvmLibcTgammafTest, NegativeIntegers) {
  const float INPUTS[] = {-1.0f, -2.0f, -42.0f, -0x1p23f, neg_max_normal};

  for (float x : INPUTS) {
    EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, LIBC_NAMESPACE::tgammaf(x), FE_INVALID);
    EXPECT_MATH_ERRNO(EDOM);
  }
}

TEST_F(LlvmLibcTgammafTest, ExactFactorials) {
  constexpr RoundingMode MODES[] = {RoundingMode::Nearest, RoundingMode::Upward,
                                    RoundingMode::Downward,
                                    RoundingMode::TowardZero};

  for (RoundingMode mode : MODES) {
    ForceRoundingMode rounding(mode);
    if (!rounding.success)
      continue;

    float factorial = 1.0f;
    for (int n = 1; n <= 14; ++n) {
      float x = static_cast<float>(n);
      EXPECT_FP_EQ_WITH_EXCEPTION(factorial, LIBC_NAMESPACE::tgammaf(x), 0);
      EXPECT_MATH_ERRNO(0);
      factorial *= x;
    }
  }
}

// Largest x for which tgamma(x) is finite in all rounding modes.
TEST_F(LlvmLibcTgammafTest, LargestFinite) {
  EXPECT_FP_EQ_ALL_ROUNDING(0x1.ffff02p127f, 0x1.ffff04p127f, 0x1.ffff02p127f,
                            0x1.ffff02p127f,
                            LIBC_NAMESPACE::tgammaf(0x1.18521ep5f));
  EXPECT_MATH_ERRNO(0);
}

// tgamma(-34.5) ~ 2^-128.7
TEST_F(LlvmLibcTgammafTest, SubnormalResult) {
  EXPECT_FP_EQ_WITH_EXCEPTION(-0x1.3a7e5p-129f, LIBC_NAMESPACE::tgammaf(-34.5f),
                              FE_UNDERFLOW | FE_INEXACT);
  EXPECT_MATH_ERRNO(ERANGE);
}

TEST_F(LlvmLibcTgammafTest, Overflow) {
  const float POS_INPUTS[] = {0x1.18522p+5f, max_normal, min_denormal};
  const float NEG_INPUTS[] = {-0x1p-128f, -min_denormal};

  constexpr RoundingMode MODES[] = {RoundingMode::Nearest, RoundingMode::Upward,
                                    RoundingMode::Downward,
                                    RoundingMode::TowardZero};

  for (RoundingMode mode : MODES) {
    ForceRoundingMode rounding(mode);
    if (!rounding.success)
      continue;

    bool pos_to_inf =
        mode == RoundingMode::Nearest || mode == RoundingMode::Upward;
    for (float x : POS_INPUTS) {
      EXPECT_FP_EQ_WITH_EXCEPTION(pos_to_inf ? inf : max_normal,
                                  LIBC_NAMESPACE::tgammaf(x),
                                  FE_OVERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);
    }

    bool neg_to_inf =
        mode == RoundingMode::Nearest || mode == RoundingMode::Downward;
    for (float x : NEG_INPUTS) {
      EXPECT_FP_EQ_WITH_EXCEPTION(neg_to_inf ? neg_inf : neg_max_normal,
                                  LIBC_NAMESPACE::tgammaf(x),
                                  FE_OVERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);
    }
  }
}

// tgamma(2^-128) lies strictly between FLT_MAX and 2^128, so it only overflows
// in RN and RU.
TEST_F(LlvmLibcTgammafTest, OverflowBoundary) {
  constexpr RoundingMode MODES[] = {RoundingMode::Nearest, RoundingMode::Upward,
                                    RoundingMode::Downward,
                                    RoundingMode::TowardZero};

  for (RoundingMode mode : MODES) {
    ForceRoundingMode rounding(mode);
    if (!rounding.success)
      continue;

    if (mode == RoundingMode::Nearest || mode == RoundingMode::Upward) {
      EXPECT_FP_EQ_WITH_EXCEPTION(inf, LIBC_NAMESPACE::tgammaf(0x1p-128f),
                                  FE_OVERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);
    } else {
      EXPECT_FP_EQ_WITH_EXCEPTION(
          max_normal, LIBC_NAMESPACE::tgammaf(0x1p-128f), FE_INEXACT);
#ifndef LIBC_MATH_HAS_NO_EXCEPT
      EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(FE_OVERFLOW), 0);
#endif // !LIBC_MATH_HAS_NO_EXCEPT
      EXPECT_MATH_ERRNO(0);
    }
  }
}

TEST_F(LlvmLibcTgammafTest, Underflow) {
  constexpr RoundingMode MODES[] = {RoundingMode::Nearest, RoundingMode::Upward,
                                    RoundingMode::Downward,
                                    RoundingMode::TowardZero};

  for (RoundingMode mode : MODES) {
    ForceRoundingMode rounding(mode);
    if (!rounding.success)
      continue;

    // tgamma(-42.5) < 0
    EXPECT_FP_EQ_WITH_EXCEPTION(
        mode == RoundingMode::Downward ? -min_denormal : neg_zero,
        LIBC_NAMESPACE::tgammaf(-42.5f), FE_UNDERFLOW | FE_INEXACT);
    EXPECT_MATH_ERRNO(ERANGE);

    // tgamma(-43.5) > 0
    EXPECT_FP_EQ_WITH_EXCEPTION(
        mode == RoundingMode::Upward ? min_denormal : zero,
        LIBC_NAMESPACE::tgammaf(-43.5f), FE_UNDERFLOW | FE_INEXACT);
    EXPECT_MATH_ERRNO(ERANGE);
  }
}
