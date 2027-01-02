//===-- Unittests for sincosf16 -------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "src/math/sincosf16.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"

static float16 return_sin_or_cos(float16 x, bool ret_sin) {
  float16 sin, cos;
  LIBC_NAMESPACE::sincosf16(x, &sin, &cos);
  return ret_sin ? sin : cos;
}

using LlvmLibcSincosf16Test = LIBC_NAMESPACE::testing::FPTest<float16>;

TEST_F(LlvmLibcSincosf16Test, SpecialNumbersSin) {
  EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, return_sin_or_cos(sNaN, true), FE_INVALID);
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ(aNaN, return_sin_or_cos(aNaN, true));
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ(zero, return_sin_or_cos(zero, true));
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ(neg_zero, return_sin_or_cos(neg_zero, true));
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ(aNaN, return_sin_or_cos(inf, true));
  EXPECT_MATH_ERRNO(EDOM);

  EXPECT_FP_EQ(aNaN, return_sin_or_cos(neg_inf, true));
  EXPECT_MATH_ERRNO(EDOM);
}

TEST_F(LlvmLibcSincosf16Test, SpecialNumbersCos) {
  EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, return_sin_or_cos(sNaN, false), FE_INVALID);
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ(aNaN, return_sin_or_cos(aNaN, false));
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ(1.0f, return_sin_or_cos(zero, false));
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ(1.0f, return_sin_or_cos(neg_zero, false));
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ(aNaN, return_sin_or_cos(inf, false));
  EXPECT_MATH_ERRNO(EDOM);

  EXPECT_FP_EQ(aNaN, return_sin_or_cos(neg_inf, false));
  EXPECT_MATH_ERRNO(EDOM);
}
