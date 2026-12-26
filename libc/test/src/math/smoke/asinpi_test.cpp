//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for asinpi.
///
//===----------------------------------------------------------------------===//

#include "hdr/fenv_macros.h"
#include "hdr/math_macros.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/math/asinpi.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"

using LlvmLibcAsinpiTest = LIBC_NAMESPACE::testing::FPTest<double>;

TEST_F(LlvmLibcAsinpiTest, SpecialNumbers) {
  EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(aNaN, LIBC_NAMESPACE::asinpi(sNaN),
                                           FE_INVALID);
  EXPECT_FP_EQ_ALL_ROUNDING(aNaN, LIBC_NAMESPACE::asinpi(aNaN));
  EXPECT_FP_EQ_ALL_ROUNDING(zero, LIBC_NAMESPACE::asinpi(zero));
  EXPECT_FP_EQ_ALL_ROUNDING(neg_zero, LIBC_NAMESPACE::asinpi(neg_zero));
  EXPECT_FP_EQ_ALL_ROUNDING(aNaN, LIBC_NAMESPACE::asinpi(inf));
  EXPECT_FP_EQ_ALL_ROUNDING(aNaN, LIBC_NAMESPACE::asinpi(neg_inf));
  EXPECT_FP_EQ_ALL_ROUNDING(aNaN, LIBC_NAMESPACE::asinpi(2.0));
  EXPECT_FP_EQ_ALL_ROUNDING(aNaN, LIBC_NAMESPACE::asinpi(-2.0));
  EXPECT_FP_EQ(0.5, LIBC_NAMESPACE::asinpi(1.0));
  EXPECT_FP_EQ(-0.5, LIBC_NAMESPACE::asinpi(-1.0));
}

#ifndef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
TEST_F(LlvmLibcAsinpiTest, UnderflowBoundary) {
  // x = 0x1.921fb54442d18p-1021 < pi * 2^-1022 has asinpi(x) ~ 2^-1022 -
  // 0.3511 * 2^-1075, which rounds to min_normal in 53-bit unbounded
  // FE_TONEAREST.
  LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
  EXPECT_FP_EQ(min_normal, LIBC_NAMESPACE::asinpi(0x1.921fb54442d18p-1021));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
  constexpr int IEEE_EXCEPT =
      FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW | FE_INEXACT;
  if (math_errhandling & MATH_ERREXCEPT) {
    int expected_exc = LIBC_NAMESPACE::fputil::UNDERFLOW_AFTER_ROUNDING
                           ? FE_INEXACT
                           : (FE_UNDERFLOW | FE_INEXACT);
    EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT), expected_exc);
  }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
}
#endif // !LIBC_MATH_HAS_SKIP_ACCURATE_PASS

#ifdef LIBC_TEST_FTZ_DAZ

using namespace LIBC_NAMESPACE::testing;

TEST_F(LlvmLibcAsinpiTest, FTZMode) {
  ModifyMXCSR mxcsr(FTZ);

  EXPECT_TRUE(zero == LIBC_NAMESPACE::asinpi(min_denormal));
}

TEST_F(LlvmLibcAsinpiTest, DAZMode) {
  ModifyMXCSR mxcsr(DAZ);

  EXPECT_TRUE(zero == LIBC_NAMESPACE::asinpi(min_denormal));
}

TEST_F(LlvmLibcAsinpiTest, FTZDAZMode) {
  ModifyMXCSR mxcsr(FTZ | DAZ);

  EXPECT_TRUE(zero == LIBC_NAMESPACE::asinpi(min_denormal));
}

#endif
