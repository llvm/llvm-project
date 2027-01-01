//===-- Unittests for tan -------------------------------------------------===//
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
#include "src/math/tan.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"

using LlvmLibcTanTest = LIBC_NAMESPACE::testing::FPTest<double>;

using LIBC_NAMESPACE::testing::tlog;

TEST_F(LlvmLibcTanTest, SpecialNumbers) {
  EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, LIBC_NAMESPACE::tan(sNaN), FE_INVALID);
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ_ALL_ROUNDING(aNaN, LIBC_NAMESPACE::tan(aNaN));
  EXPECT_FP_EQ_ALL_ROUNDING(aNaN, LIBC_NAMESPACE::tan(inf));
  EXPECT_FP_EQ_ALL_ROUNDING(aNaN, LIBC_NAMESPACE::tan(neg_inf));
  EXPECT_FP_EQ_ALL_ROUNDING(zero, LIBC_NAMESPACE::tan(zero));
  EXPECT_FP_EQ_ALL_ROUNDING(neg_zero, LIBC_NAMESPACE::tan(neg_zero));
  EXPECT_FP_EQ(0x1.0p-50, LIBC_NAMESPACE::tan(0x1.0p-50));
  EXPECT_FP_EQ(min_normal, LIBC_NAMESPACE::tan(min_normal));
  EXPECT_FP_EQ(min_denormal, LIBC_NAMESPACE::tan(min_denormal));
}

TEST_F(LlvmLibcTanTest, TinyInputs) {
  // Odd-significand tiny normal inputs whose non-FMA product x * 2^-54 is
  // subnormal and can round to ulp(x)/2.
  EXPECT_FP_EQ_ALL_ROUNDING(0x1.fe48bdeead11fp-1017, 0x1.fe48bdeead120p-1017,
                            0x1.fe48bdeead11fp-1017, 0x1.fe48bdeead11fp-1017,
                            LIBC_NAMESPACE::tan(0x1.fe48bdeead11fp-1017));
  EXPECT_FP_EQ_ALL_ROUNDING(-0x1.fe48bdeead11fp-1017, -0x1.fe48bdeead11fp-1017,
                            -0x1.fe48bdeead120p-1017, -0x1.fe48bdeead11fp-1017,
                            LIBC_NAMESPACE::tan(-0x1.fe48bdeead11fp-1017));
  EXPECT_FP_EQ_ALL_ROUNDING(0x1.fffffffffffffp-969, 0x1.0p-968,
                            0x1.fffffffffffffp-969, 0x1.fffffffffffffp-969,
                            LIBC_NAMESPACE::tan(0x1.fffffffffffffp-969));
  EXPECT_FP_EQ_ALL_ROUNDING(-0x1.fffffffffffffp-969, -0x1.fffffffffffffp-969,
                            -0x1.0p-968, -0x1.fffffffffffffp-969,
                            LIBC_NAMESPACE::tan(-0x1.fffffffffffffp-969));
  // Boundary between subnormal and normal.
  EXPECT_FP_EQ_ALL_ROUNDING(min_denormal, 0x0.0000000000002p-1022, min_denormal,
                            min_denormal, LIBC_NAMESPACE::tan(min_denormal));
  EXPECT_FP_EQ_ALL_ROUNDING(-min_denormal, -min_denormal,
                            -0x0.0000000000002p-1022, -min_denormal,
                            LIBC_NAMESPACE::tan(-min_denormal));
  EXPECT_FP_EQ_ALL_ROUNDING(max_denormal, min_normal, max_denormal,
                            max_denormal, LIBC_NAMESPACE::tan(max_denormal));
  EXPECT_FP_EQ_ALL_ROUNDING(-max_denormal, -max_denormal, -min_normal,
                            -max_denormal, LIBC_NAMESPACE::tan(-max_denormal));
  EXPECT_FP_EQ_ALL_ROUNDING(min_normal, 0x1.0000000000001p-1022, min_normal,
                            min_normal, LIBC_NAMESPACE::tan(min_normal));
  EXPECT_FP_EQ_ALL_ROUNDING(-min_normal, -min_normal, -0x1.0000000000001p-1022,
                            -min_normal, LIBC_NAMESPACE::tan(-min_normal));

  // Subnormal inputs raise FE_UNDERFLOW; tiny normal inputs must raise only
  // FE_INEXACT without spurious FE_UNDERFLOW.
  EXPECT_FP_EQ_WITH_EXCEPTION(min_denormal, LIBC_NAMESPACE::tan(min_denormal),
                              FE_UNDERFLOW | FE_INEXACT);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_UPWARD(
      min_normal, LIBC_NAMESPACE::tan(max_denormal), FE_UNDERFLOW | FE_INEXACT);
#ifndef LIBC_MATH_HAS_NO_EXCEPT
  if (math_errhandling & MATH_ERREXCEPT) {
    LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
    EXPECT_FP_EQ(0x1.fe48bdeead11fp-1017,
                 LIBC_NAMESPACE::tan(0x1.fe48bdeead11fp-1017));
    EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(FE_ALL_EXCEPT), FE_INEXACT);
  }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
}

#ifdef LIBC_TEST_FTZ_DAZ

using namespace LIBC_NAMESPACE::testing;

TEST_F(LlvmLibcTanTest, FTZMode) {
  ModifyMXCSR mxcsr(FTZ);

  EXPECT_FP_EQ(0.0, LIBC_NAMESPACE::tan(min_denormal));
  EXPECT_FP_EQ(0.0, LIBC_NAMESPACE::tan(max_denormal));
}

TEST_F(LlvmLibcTanTest, DAZMode) {
  ModifyMXCSR mxcsr(DAZ);

  EXPECT_FP_EQ(0.0, LIBC_NAMESPACE::tan(min_denormal));
  EXPECT_FP_EQ(0.0, LIBC_NAMESPACE::tan(max_denormal));
}

TEST_F(LlvmLibcTanTest, FTZDAZMode) {
  ModifyMXCSR mxcsr(FTZ | DAZ);

  EXPECT_FP_EQ(0.0, LIBC_NAMESPACE::tan(min_denormal));
  EXPECT_FP_EQ(0.0, LIBC_NAMESPACE::tan(max_denormal));
}

#endif
