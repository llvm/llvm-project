//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the Unittests of the atan2bf16 function.
///
//===----------------------------------------------------------------------===//

#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/bfloat16.h"
#include "src/__support/FPUtil/cast.h"
#include "src/math/atan2bf16.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"

using LlvmLibcAtan2Bf16Test = LIBC_NAMESPACE::testing::FPTest<bfloat16>;

static constexpr bfloat16 one =
    LIBC_NAMESPACE::fputil::FPBits<bfloat16>::one().get_val();
static constexpr bfloat16 neg_one =
    LIBC_NAMESPACE::fputil::FPBits<bfloat16>::one(LIBC_NAMESPACE::Sign::NEG)
        .get_val();

TEST_F(LlvmLibcAtan2Bf16Test, SpecialNumbers) {
  using LIBC_NAMESPACE::fputil::cast;
  constexpr bfloat16 PI = cast<bfloat16>(0x1.921fb6p+1f);
  constexpr bfloat16 PI_OVER_2 = cast<bfloat16>(0x1.921fb6p+0f);
  constexpr bfloat16 PI_OVER_4 = cast<bfloat16>(0x1.921fb6p-1f);
  constexpr bfloat16 THREE_PI_OVER_4 = cast<bfloat16>(0x1.2d97c8p+1f);

  EXPECT_FP_EQ(PI, LIBC_NAMESPACE::atan2bf16(zero, neg_zero));
  EXPECT_FP_EQ(-PI, LIBC_NAMESPACE::atan2bf16(neg_zero, neg_zero));
  EXPECT_FP_EQ(PI, LIBC_NAMESPACE::atan2bf16(zero, neg_inf));
  EXPECT_FP_EQ(-PI, LIBC_NAMESPACE::atan2bf16(neg_zero, neg_inf));
  EXPECT_FP_EQ(PI_OVER_2, LIBC_NAMESPACE::atan2bf16(inf, zero));
  EXPECT_FP_EQ(PI_OVER_2, LIBC_NAMESPACE::atan2bf16(inf, neg_zero));
  EXPECT_FP_EQ(-PI_OVER_2, LIBC_NAMESPACE::atan2bf16(neg_inf, zero));
  EXPECT_FP_EQ(-PI_OVER_2, LIBC_NAMESPACE::atan2bf16(neg_inf, neg_zero));
  EXPECT_FP_EQ(PI_OVER_4, LIBC_NAMESPACE::atan2bf16(inf, inf));
  EXPECT_FP_EQ(-PI_OVER_4, LIBC_NAMESPACE::atan2bf16(neg_inf, inf));
  EXPECT_FP_EQ(THREE_PI_OVER_4, LIBC_NAMESPACE::atan2bf16(inf, neg_inf));
  EXPECT_FP_EQ(-THREE_PI_OVER_4, LIBC_NAMESPACE::atan2bf16(neg_inf, neg_inf));

  EXPECT_FP_EQ_ALL_ROUNDING(aNaN, LIBC_NAMESPACE::atan2bf16(aNaN, zero));
  EXPECT_FP_EQ_ALL_ROUNDING(aNaN, LIBC_NAMESPACE::atan2bf16(one, aNaN));
  EXPECT_FP_EQ_ALL_ROUNDING(zero, LIBC_NAMESPACE::atan2bf16(one, inf));
  EXPECT_FP_EQ_ALL_ROUNDING(neg_zero, LIBC_NAMESPACE::atan2bf16(neg_one, inf));

  EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, LIBC_NAMESPACE::atan2bf16(sNaN, sNaN),
                              FE_INVALID);
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, LIBC_NAMESPACE::atan2bf16(sNaN, one),
                              FE_INVALID);
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, LIBC_NAMESPACE::atan2bf16(one, sNaN),
                              FE_INVALID);
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ(aNaN, LIBC_NAMESPACE::atan2bf16(aNaN, zero));
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ(aNaN, LIBC_NAMESPACE::atan2bf16(one, aNaN));
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ(zero, LIBC_NAMESPACE::atan2bf16(zero, zero));
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ(neg_zero, LIBC_NAMESPACE::atan2bf16(neg_zero, zero));
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ(zero, LIBC_NAMESPACE::atan2bf16(one, inf));
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ(neg_zero, LIBC_NAMESPACE::atan2bf16(neg_one, inf));
  EXPECT_MATH_ERRNO(0);
}

TEST_F(LlvmLibcAtan2Bf16Test, InRange) {
  using LIBC_NAMESPACE::fputil::cast;
  // atan2(1, 1) = pi/4
  EXPECT_FP_EQ(cast<bfloat16>(0x1.921fb6p-1f),
               LIBC_NAMESPACE::atan2bf16(one, one));
  EXPECT_MATH_ERRNO(0);

  // atan2(0, 1) = 0
  EXPECT_FP_EQ(zero, LIBC_NAMESPACE::atan2bf16(zero, one));
  EXPECT_MATH_ERRNO(0);
}
