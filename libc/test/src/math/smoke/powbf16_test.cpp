//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Smoke test for powbf16.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "src/__support/FPUtil/bfloat16.h"
#include "src/math/powbf16.h"
#include "test/UnitTest/FEnvSafeTest.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"

class LlvmLibcPowBf16Test : public LIBC_NAMESPACE::testing::FEnvSafeTest {
public:
  DECLARE_SPECIAL_CONSTANTS(bfloat16)
};

TEST_F(LlvmLibcPowBf16Test, SpecialNumbers) {
  EXPECT_FP_EQ_ALL_ROUNDING(bfloat16(1.0f),
                            LIBC_NAMESPACE::powbf16(aNaN, bfloat16(0.0f)));
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(
      aNaN, LIBC_NAMESPACE::powbf16(sNaN, bfloat16(1.0f)), FE_INVALID);
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(
      aNaN, LIBC_NAMESPACE::powbf16(bfloat16(-2.0f), bfloat16(0.5f)),
      FE_INVALID);

  EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(
      neg_inf, LIBC_NAMESPACE::powbf16(neg_zero, bfloat16(-7.0f)),
      FE_DIVBYZERO);
  EXPECT_MATH_ERRNO(ERANGE);

  EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(
      inf, LIBC_NAMESPACE::powbf16(bfloat16(-0.0f), bfloat16(-2.0f)),
      FE_DIVBYZERO);
  EXPECT_MATH_ERRNO(ERANGE);

  EXPECT_FP_EQ_ALL_ROUNDING(neg_zero,
                            LIBC_NAMESPACE::powbf16(neg_zero, bfloat16(7.0f)));
  EXPECT_FP_EQ_ALL_ROUNDING(
      bfloat16(1.0f),
      LIBC_NAMESPACE::powbf16(bfloat16(-1.0f), bfloat16(-6.0f)));
  EXPECT_FP_EQ_ALL_ROUNDING(neg_inf,
                            LIBC_NAMESPACE::powbf16(neg_inf, bfloat16(7.0f)));
}

TEST_F(LlvmLibcPowBf16Test, IntegerPowers) {
  EXPECT_FP_EQ_ALL_ROUNDING(
      bfloat16(8.0f), LIBC_NAMESPACE::powbf16(bfloat16(2.0f), bfloat16(3.0f)));
  EXPECT_FP_EQ_ALL_ROUNDING(
      bfloat16(-8.0f),
      LIBC_NAMESPACE::powbf16(bfloat16(-2.0f), bfloat16(3.0f)));
  EXPECT_FP_EQ_ALL_ROUNDING(
      bfloat16(0.25f),
      LIBC_NAMESPACE::powbf16(bfloat16(-2.0f), bfloat16(-2.0f)));
  EXPECT_FP_EQ_ALL_ROUNDING(
      bfloat16(1.5f) * bfloat16(1.5f) * bfloat16(1.5f) * bfloat16(1.5f) *
          bfloat16(1.5f) * bfloat16(1.5f) * bfloat16(1.5f),
      LIBC_NAMESPACE::powbf16(bfloat16(1.5f), bfloat16(7.0f)));

  EXPECT_FP_EQ_ALL_ROUNDING(bfloat16(1.5f), bfloat16(1.5f));
}

TEST_F(LlvmLibcPowBf16Test, OverflowUnderflow) {
  EXPECT_FP_EQ_WITH_EXCEPTION(
      inf, LIBC_NAMESPACE::powbf16(bfloat16(2.0f), bfloat16(128.0f)),
      FE_OVERFLOW | FE_INEXACT);
  EXPECT_MATH_ERRNO(ERANGE);

  EXPECT_FP_EQ_WITH_EXCEPTION(
      zero, LIBC_NAMESPACE::powbf16(bfloat16(2.0f), bfloat16(-134.0f)),
      FE_UNDERFLOW | FE_INEXACT);
  EXPECT_MATH_ERRNO(ERANGE);
}

TEST_F(LlvmLibcPowBf16Test, SubnormalInputs) {
  const bfloat16 min_subnormal = bfloat16(0x1p-133f);
  EXPECT_FP_EQ_WITH_EXCEPTION(
      zero, LIBC_NAMESPACE::powbf16(min_subnormal, bfloat16(8.0f)),
      FE_UNDERFLOW | FE_INEXACT);
  EXPECT_FP_EQ_WITH_EXCEPTION(
      inf, LIBC_NAMESPACE::powbf16(min_subnormal, bfloat16(-1.0f)),
      FE_OVERFLOW | FE_INEXACT);
}
