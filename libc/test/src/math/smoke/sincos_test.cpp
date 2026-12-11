//===-- Unittests for sincos ----------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "hdr/math_macros.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/macros/optimization.h"
#include "src/math/sincos.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"

using LlvmLibcSincosTest = LIBC_NAMESPACE::testing::FPTest<double>;

TEST_F(LlvmLibcSincosTest, SpecialNumbers) {
  double sin_x, cos_x;

  LIBC_NAMESPACE::sincos(sNaN, &sin_x, &cos_x);
  EXPECT_FP_EQ_ALL_ROUNDING(aNaN, cos_x);
  EXPECT_FP_EQ_ALL_ROUNDING(aNaN, sin_x);
  EXPECT_MATH_ERRNO(0);

  LIBC_NAMESPACE::sincos(aNaN, &sin_x, &cos_x);
  EXPECT_FP_EQ_ALL_ROUNDING(aNaN, cos_x);
  EXPECT_FP_EQ_ALL_ROUNDING(aNaN, sin_x);

  LIBC_NAMESPACE::sincos(zero, &sin_x, &cos_x);
  EXPECT_FP_EQ_ALL_ROUNDING(1.0, cos_x);
  EXPECT_FP_EQ_ALL_ROUNDING(0.0, sin_x);

  LIBC_NAMESPACE::sincos(neg_zero, &sin_x, &cos_x);
  EXPECT_FP_EQ_ALL_ROUNDING(1.0, cos_x);
  EXPECT_FP_EQ_ALL_ROUNDING(neg_zero, sin_x);

  LIBC_NAMESPACE::sincos(inf, &sin_x, &cos_x);
  EXPECT_FP_EQ_ALL_ROUNDING(aNaN, cos_x);
  EXPECT_FP_EQ_ALL_ROUNDING(aNaN, sin_x);
  EXPECT_MATH_ERRNO(EDOM);

  LIBC_NAMESPACE::sincos(neg_inf, &sin_x, &cos_x);
  EXPECT_FP_EQ_ALL_ROUNDING(aNaN, cos_x);
  EXPECT_FP_EQ_ALL_ROUNDING(aNaN, sin_x);
  EXPECT_MATH_ERRNO(EDOM);

  LIBC_NAMESPACE::sincos(0x1.0p-28, &sin_x, &cos_x);
  EXPECT_FP_EQ(1.0, cos_x);
  EXPECT_FP_EQ(0x1.0p-28, sin_x);
}

static double sin_part(double x) {
  double s, c;
  LIBC_NAMESPACE::sincos(x, &s, &c);
  return s;
}

static double cos_part(double x) {
  double s, c;
  LIBC_NAMESPACE::sincos(x, &s, &c);
  return c;
}

TEST_F(LlvmLibcSincosTest, TinyInputs) {
  EXPECT_FP_EQ_ALL_ROUNDING(0x1.fe48bdeead11fp-1017, 0x1.fe48bdeead11fp-1017,
                            0x1.fe48bdeead11ep-1017, 0x1.fe48bdeead11ep-1017,
                            sin_part(0x1.fe48bdeead11fp-1017));
  EXPECT_FP_EQ_ALL_ROUNDING(1.0, 1.0, 0x1.fffffffffffffp-1,
                            0x1.fffffffffffffp-1,
                            cos_part(0x1.fe48bdeead11fp-1017));
  EXPECT_FP_EQ_ALL_ROUNDING(-0x1.fe48bdeead11fp-1017, -0x1.fe48bdeead11ep-1017,
                            -0x1.fe48bdeead11fp-1017, -0x1.fe48bdeead11ep-1017,
                            sin_part(-0x1.fe48bdeead11fp-1017));
  EXPECT_FP_EQ_ALL_ROUNDING(0x1.fffffffffffffp-969, 0x1.fffffffffffffp-969,
                            0x1.ffffffffffffep-969, 0x1.ffffffffffffep-969,
                            sin_part(0x1.fffffffffffffp-969));
  EXPECT_FP_EQ_ALL_ROUNDING(-0x1.fffffffffffffp-969, -0x1.ffffffffffffep-969,
                            -0x1.fffffffffffffp-969, -0x1.ffffffffffffep-969,
                            sin_part(-0x1.fffffffffffffp-969));
  EXPECT_FP_EQ_ALL_ROUNDING(min_normal, min_normal, max_denormal, max_denormal,
                            sin_part(min_normal));
  EXPECT_FP_EQ_ALL_ROUNDING(-min_normal, -max_denormal, -min_normal,
                            -max_denormal, sin_part(-min_normal));
  EXPECT_FP_EQ_ALL_ROUNDING(min_denormal, min_denormal, zero, zero,
                            sin_part(min_denormal));
  EXPECT_FP_EQ_ALL_ROUNDING(-min_denormal, neg_zero, -min_denormal, neg_zero,
                            sin_part(-min_denormal));

  EXPECT_FP_EQ_WITH_EXCEPTION(min_denormal, sin_part(min_denormal),
                              FE_UNDERFLOW | FE_INEXACT);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_DOWNWARD(
      max_denormal, sin_part(min_normal), FE_UNDERFLOW | FE_INEXACT);
#ifndef LIBC_MATH_HAS_NO_EXCEPT
  if (math_errhandling & MATH_ERREXCEPT) {
    LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
    EXPECT_FP_EQ(0x1.fe48bdeead11fp-1017, sin_part(0x1.fe48bdeead11fp-1017));
    EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(FE_ALL_EXCEPT), FE_INEXACT);
  }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
}
