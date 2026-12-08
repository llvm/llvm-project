//===-- Unittests for atan ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "hdr/fenv_macros.h"
#include "hdr/math_macros.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/macros/optimization.h"
#include "src/math/atan.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"

using LlvmLibcAtanTest = LIBC_NAMESPACE::testing::FPTest<double>;

TEST_F(LlvmLibcAtanTest, SpecialNumbers) {
  EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, LIBC_NAMESPACE::atan(sNaN), FE_INVALID);
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ_ALL_ROUNDING(aNaN, LIBC_NAMESPACE::atan(aNaN));
  EXPECT_FP_EQ_ALL_ROUNDING(zero, LIBC_NAMESPACE::atan(zero));
  EXPECT_FP_EQ_ALL_ROUNDING(neg_zero, LIBC_NAMESPACE::atan(neg_zero));
  // atan(+-Inf) = +- pi/2.
  EXPECT_FP_EQ(0x1.921fb54442d18p0, LIBC_NAMESPACE::atan(inf));
  EXPECT_FP_EQ(-0x1.921fb54442d18p0, LIBC_NAMESPACE::atan(neg_inf));
  // atan(+-1) = +- pi/4.
  EXPECT_FP_EQ(0x1.921fb54442d18p-1, LIBC_NAMESPACE::atan(1.0));
  EXPECT_FP_EQ(-0x1.921fb54442d18p-1, LIBC_NAMESPACE::atan(-1.0));
}

#ifndef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
TEST_F(LlvmLibcAtanTest, TinyInputs) {
  EXPECT_FP_EQ_ALL_ROUNDING(0x1.fe48bdeead11fp-1017, 0x1.fe48bdeead11fp-1017,
                            0x1.fe48bdeead11ep-1017, 0x1.fe48bdeead11ep-1017,
                            LIBC_NAMESPACE::atan(0x1.fe48bdeead11fp-1017));
  EXPECT_FP_EQ_ALL_ROUNDING(-0x1.fe48bdeead11fp-1017, -0x1.fe48bdeead11ep-1017,
                            -0x1.fe48bdeead11fp-1017, -0x1.fe48bdeead11ep-1017,
                            LIBC_NAMESPACE::atan(-0x1.fe48bdeead11fp-1017));
  EXPECT_FP_EQ_ALL_ROUNDING(0x1.fffffffffffffp-969, 0x1.fffffffffffffp-969,
                            0x1.ffffffffffffep-969, 0x1.ffffffffffffep-969,
                            LIBC_NAMESPACE::atan(0x1.fffffffffffffp-969));
  EXPECT_FP_EQ_ALL_ROUNDING(-0x1.fffffffffffffp-969, -0x1.ffffffffffffep-969,
                            -0x1.fffffffffffffp-969, -0x1.ffffffffffffep-969,
                            LIBC_NAMESPACE::atan(-0x1.fffffffffffffp-969));
  EXPECT_FP_EQ_ALL_ROUNDING(min_normal, min_normal, max_denormal, max_denormal,
                            LIBC_NAMESPACE::atan(min_normal));
  EXPECT_FP_EQ_ALL_ROUNDING(-min_normal, -max_denormal, -min_normal,
                            -max_denormal, LIBC_NAMESPACE::atan(-min_normal));
  EXPECT_FP_EQ_ALL_ROUNDING(min_denormal, min_denormal, zero, zero,
                            LIBC_NAMESPACE::atan(min_denormal));
  EXPECT_FP_EQ_ALL_ROUNDING(-min_denormal, neg_zero, -min_denormal, neg_zero,
                            LIBC_NAMESPACE::atan(-min_denormal));

  EXPECT_FP_EQ_WITH_EXCEPTION(min_denormal, LIBC_NAMESPACE::atan(min_denormal),
                              FE_UNDERFLOW | FE_INEXACT);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_DOWNWARD(
      max_denormal, LIBC_NAMESPACE::atan(min_normal),
      FE_UNDERFLOW | FE_INEXACT);
#ifndef LIBC_MATH_HAS_NO_EXCEPT
  if (math_errhandling & MATH_ERREXCEPT) {
    LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
    EXPECT_FP_EQ(0x1.fe48bdeead11fp-1017,
                 LIBC_NAMESPACE::atan(0x1.fe48bdeead11fp-1017));
    EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(FE_ALL_EXCEPT), FE_INEXACT);
  }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
}
#endif // !LIBC_MATH_HAS_SKIP_ACCURATE_PASS
