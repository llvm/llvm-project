//===-- Unittests for sin -------------------------------------------------===//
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
#include "src/__support/macros/properties/cpu_features.h"
#include "src/math/sin.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"

using LlvmLibcSinTest = LIBC_NAMESPACE::testing::FPTest<double>;

using LIBC_NAMESPACE::testing::tlog;

TEST_F(LlvmLibcSinTest, SpecialNumbers) {
  EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, LIBC_NAMESPACE::sin(sNaN), FE_INVALID);
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ_ALL_ROUNDING(aNaN, LIBC_NAMESPACE::sin(aNaN));
  EXPECT_FP_EQ_ALL_ROUNDING(aNaN, LIBC_NAMESPACE::sin(inf));
  EXPECT_FP_EQ_ALL_ROUNDING(aNaN, LIBC_NAMESPACE::sin(neg_inf));
  EXPECT_FP_EQ_ALL_ROUNDING(zero, LIBC_NAMESPACE::sin(zero));
  EXPECT_FP_EQ_ALL_ROUNDING(neg_zero, LIBC_NAMESPACE::sin(neg_zero));
  EXPECT_FP_EQ(0x1.0p-50, LIBC_NAMESPACE::sin(0x1.0p-50));
  EXPECT_FP_EQ(min_normal, LIBC_NAMESPACE::sin(min_normal));
  EXPECT_FP_EQ(min_denormal, LIBC_NAMESPACE::sin(min_denormal));
}

#if !(defined(LIBC_MATH_HAS_SKIP_ACCURATE_PASS) &&                             \
      defined(LIBC_MATH_HAS_SMALL_TABLES) &&                                   \
      !defined(LIBC_TARGET_CPU_HAS_FPU_DOUBLE))
TEST_F(LlvmLibcSinTest, TinyInputs) {
  // Odd-significand tiny normal inputs whose non-FMA product x * 2^-54 is
  // subnormal and can round to ulp(x)/2.
  EXPECT_FP_EQ_ALL_ROUNDING(0x1.fe48bdeead11fp-1017, 0x1.fe48bdeead11fp-1017,
                            0x1.fe48bdeead11ep-1017, 0x1.fe48bdeead11ep-1017,
                            LIBC_NAMESPACE::sin(0x1.fe48bdeead11fp-1017));
  EXPECT_FP_EQ_ALL_ROUNDING(-0x1.fe48bdeead11fp-1017, -0x1.fe48bdeead11ep-1017,
                            -0x1.fe48bdeead11fp-1017, -0x1.fe48bdeead11ep-1017,
                            LIBC_NAMESPACE::sin(-0x1.fe48bdeead11fp-1017));
  EXPECT_FP_EQ_ALL_ROUNDING(0x1.fffffffffffffp-969, 0x1.fffffffffffffp-969,
                            0x1.ffffffffffffep-969, 0x1.ffffffffffffep-969,
                            LIBC_NAMESPACE::sin(0x1.fffffffffffffp-969));
  EXPECT_FP_EQ_ALL_ROUNDING(-0x1.fffffffffffffp-969, -0x1.ffffffffffffep-969,
                            -0x1.fffffffffffffp-969, -0x1.ffffffffffffep-969,
                            LIBC_NAMESPACE::sin(-0x1.fffffffffffffp-969));
  // Boundary between normal and subnormal, and signed-zero boundary.
  EXPECT_FP_EQ_ALL_ROUNDING(min_normal, min_normal, max_denormal, max_denormal,
                            LIBC_NAMESPACE::sin(min_normal));
  EXPECT_FP_EQ_ALL_ROUNDING(-min_normal, -max_denormal, -min_normal,
                            -max_denormal, LIBC_NAMESPACE::sin(-min_normal));
  EXPECT_FP_EQ_ALL_ROUNDING(min_denormal, min_denormal, zero, zero,
                            LIBC_NAMESPACE::sin(min_denormal));
  EXPECT_FP_EQ_ALL_ROUNDING(-min_denormal, neg_zero, -min_denormal, neg_zero,
                            LIBC_NAMESPACE::sin(-min_denormal));

  // Subnormal results raise FE_UNDERFLOW; tiny normal inputs strictly above
  // min_normal must raise only FE_INEXACT without spurious FE_UNDERFLOW.
  EXPECT_FP_EQ_WITH_EXCEPTION(min_denormal, LIBC_NAMESPACE::sin(min_denormal),
                              FE_UNDERFLOW | FE_INEXACT);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_DOWNWARD(
      max_denormal, LIBC_NAMESPACE::sin(min_normal), FE_UNDERFLOW | FE_INEXACT);
#ifndef LIBC_MATH_HAS_NO_EXCEPT
  if (math_errhandling & MATH_ERREXCEPT) {
    LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
    EXPECT_FP_EQ(0x1.fe48bdeead11fp-1017,
                 LIBC_NAMESPACE::sin(0x1.fe48bdeead11fp-1017));
    EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(FE_ALL_EXCEPT), FE_INEXACT);
  }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
}
#endif // !(SKIP_ACCURATE_PASS && SMALL_TABLES && !FPU_DOUBLE)

#ifdef LIBC_TEST_FTZ_DAZ

using namespace LIBC_NAMESPACE::testing;

TEST_F(LlvmLibcSinTest, FTZMode) {
  ModifyMXCSR mxcsr(FTZ);

  EXPECT_FP_EQ(0.0, LIBC_NAMESPACE::sin(min_denormal));
  EXPECT_FP_EQ(0.0, LIBC_NAMESPACE::sin(max_denormal));
}

TEST_F(LlvmLibcSinTest, DAZMode) {
  ModifyMXCSR mxcsr(DAZ);

  EXPECT_FP_EQ(0.0, LIBC_NAMESPACE::sin(min_denormal));
  EXPECT_FP_EQ(0.0, LIBC_NAMESPACE::sin(max_denormal));
}

TEST_F(LlvmLibcSinTest, FTZDAZMode) {
  ModifyMXCSR mxcsr(FTZ | DAZ);

  EXPECT_FP_EQ(0.0, LIBC_NAMESPACE::sin(min_denormal));
  EXPECT_FP_EQ(0.0, LIBC_NAMESPACE::sin(max_denormal));
}

#endif
