//===-- Unittests for atan2pif16 ------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/cast.h"
#include "src/math/atan2pif16.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"

using LlvmLibcAtan2pif16Test = LIBC_NAMESPACE::testing::FPTest<float16>;

static constexpr float16 one =
    LIBC_NAMESPACE::fputil::FPBits<float16>::one().get_val();
static constexpr float16 neg_one =
    LIBC_NAMESPACE::fputil::FPBits<float16>::one(LIBC_NAMESPACE::Sign::NEG)
        .get_val();

TEST_F(LlvmLibcAtan2pif16Test, SpecialNumbers) {
  using LIBC_NAMESPACE::fputil::cast;

  EXPECT_FP_EQ(1.0, LIBC_NAMESPACE::atan2pif16(zero, neg_zero));
  EXPECT_FP_EQ(-1.0, LIBC_NAMESPACE::atan2pif16(neg_zero, neg_zero));
  EXPECT_FP_EQ(1.0, LIBC_NAMESPACE::atan2pif16(zero, neg_inf));
  EXPECT_FP_EQ(-1.0, LIBC_NAMESPACE::atan2pif16(neg_zero, neg_inf));
  EXPECT_FP_EQ(0.5, LIBC_NAMESPACE::atan2pif16(inf, zero));
  EXPECT_FP_EQ(0.5, LIBC_NAMESPACE::atan2pif16(inf, neg_zero));
  EXPECT_FP_EQ(-0.5, LIBC_NAMESPACE::atan2pif16(neg_inf, zero));
  EXPECT_FP_EQ(-0.5, LIBC_NAMESPACE::atan2pif16(neg_inf, neg_zero));
  EXPECT_FP_EQ(0.25, LIBC_NAMESPACE::atan2pif16(inf, inf));
  EXPECT_FP_EQ(-0.25, LIBC_NAMESPACE::atan2pif16(neg_inf, inf));
  EXPECT_FP_EQ(0.75, LIBC_NAMESPACE::atan2pif16(inf, neg_inf));
  EXPECT_FP_EQ(-0.75, LIBC_NAMESPACE::atan2pif16(neg_inf, neg_inf));

  EXPECT_FP_EQ_ALL_ROUNDING(0.25, LIBC_NAMESPACE::atan2pif16(one, one));
  EXPECT_FP_EQ_ALL_ROUNDING(-0.25, LIBC_NAMESPACE::atan2pif16(neg_one, one));
  EXPECT_FP_EQ_ALL_ROUNDING(0.75, LIBC_NAMESPACE::atan2pif16(one, neg_one));
  EXPECT_FP_EQ_ALL_ROUNDING(-0.75,
                            LIBC_NAMESPACE::atan2pif16(neg_one, neg_one));

  EXPECT_FP_EQ_ALL_ROUNDING(aNaN, LIBC_NAMESPACE::atan2pif16(aNaN, zero));
  EXPECT_FP_EQ_ALL_ROUNDING(aNaN, LIBC_NAMESPACE::atan2pif16(one, aNaN));
  EXPECT_FP_EQ_ALL_ROUNDING(zero, LIBC_NAMESPACE::atan2pif16(one, inf));
  EXPECT_FP_EQ_ALL_ROUNDING(neg_zero, LIBC_NAMESPACE::atan2pif16(neg_one, inf));

  EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, LIBC_NAMESPACE::atan2pif16(sNaN, sNaN),
                              FE_INVALID);
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, LIBC_NAMESPACE::atan2pif16(sNaN, one),
                              FE_INVALID);
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, LIBC_NAMESPACE::atan2pif16(one, sNaN),
                              FE_INVALID);
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ(aNaN, LIBC_NAMESPACE::atan2pif16(aNaN, zero));
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ(aNaN, LIBC_NAMESPACE::atan2pif16(one, aNaN));
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ(zero, LIBC_NAMESPACE::atan2pif16(zero, zero));
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ(neg_zero, LIBC_NAMESPACE::atan2pif16(neg_zero, zero));
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ(zero, LIBC_NAMESPACE::atan2pif16(one, inf));
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ(neg_zero, LIBC_NAMESPACE::atan2pif16(neg_one, inf));
  EXPECT_MATH_ERRNO(0);
}

TEST_F(LlvmLibcAtan2pif16Test, InRange) {
  using LIBC_NAMESPACE::fputil::cast;
  // atan2pi(1, 1) = 1/4
  EXPECT_FP_EQ(cast<float16>(0.25), LIBC_NAMESPACE::atan2pif16(one, one));
  EXPECT_MATH_ERRNO(0);

  // atan2pi(0, 1) = 0
  EXPECT_FP_EQ(zero, LIBC_NAMESPACE::atan2pif16(zero, one));
  EXPECT_MATH_ERRNO(0);
}
