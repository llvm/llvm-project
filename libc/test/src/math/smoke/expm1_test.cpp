//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Smoke tests for expm1.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "hdr/math_macros.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/math/expm1.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"

using LlvmLibcExpm1Test = LIBC_NAMESPACE::testing::FPTest<double>;

TEST_F(LlvmLibcExpm1Test, SpecialNumbers) {
  const double neg_sNaN = LIBC_NAMESPACE::testing::opaque(
      FPBits::signaling_nan(Sign::NEG).get_val());
  EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, LIBC_NAMESPACE::expm1(sNaN), FE_INVALID);
  EXPECT_MATH_ERRNO(0);
  EXPECT_TRUE(FPBits(LIBC_NAMESPACE::expm1(sNaN)).is_quiet_nan());

  EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, LIBC_NAMESPACE::expm1(neg_sNaN),
                              FE_INVALID);
  EXPECT_MATH_ERRNO(0);
  EXPECT_TRUE(FPBits(LIBC_NAMESPACE::expm1(neg_sNaN)).is_quiet_nan());

  EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, LIBC_NAMESPACE::expm1(aNaN), 0);
  EXPECT_MATH_ERRNO(0);
  EXPECT_FP_EQ_WITH_EXCEPTION(neg_aNaN, LIBC_NAMESPACE::expm1(neg_aNaN), 0);
  EXPECT_MATH_ERRNO(0);
  EXPECT_FP_EQ(inf, LIBC_NAMESPACE::expm1(inf));
  EXPECT_MATH_ERRNO(0);
  EXPECT_FP_EQ_ALL_ROUNDING(-1.0, LIBC_NAMESPACE::expm1(neg_inf));
  EXPECT_MATH_ERRNO(0);

  EXPECT_FP_EQ_WITH_EXCEPTION(inf, LIBC_NAMESPACE::expm1(0x1.0p20),
                              FE_OVERFLOW);
  EXPECT_MATH_ERRNO(ERANGE);

  // Near-overflow input with hi == 1024 must not raise spurious FE_INVALID.
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_NEAREST(
      0x1.fffcd1fb6a8dap+1023, LIBC_NAMESPACE::expm1(0x1.62e42f2421d7dp+9),
      FE_INEXACT);
  EXPECT_MATH_ERRNO(0);
  EXPECT_FP_EQ_ALL_ROUNDING(0x1.fffcd1fb6a8dap+1023, 0x1.fffcd1fb6a8dap+1023,
                            0x1.fffcd1fb6a8d9p+1023, 0x1.fffcd1fb6a8d9p+1023,
                            LIBC_NAMESPACE::expm1(0x1.62e42f2421d7dp+9));

  EXPECT_FP_EQ_ALL_ROUNDING(zero, LIBC_NAMESPACE::expm1(zero));
  EXPECT_FP_EQ_ALL_ROUNDING(neg_zero, LIBC_NAMESPACE::expm1(neg_zero));

  // |x| < 2^-53, expm1(x) ~ x.
  EXPECT_FP_EQ(-0x1.23456789abcdep-55,
               LIBC_NAMESPACE::expm1(-0x1.23456789abcdep-55));
  EXPECT_FP_EQ(0x1.23456789abcdep-55,
               LIBC_NAMESPACE::expm1(0x1.23456789abcdep-55));
  // log(2^-54)
  EXPECT_FP_EQ(-1.0, LIBC_NAMESPACE::expm1(-0x1.2b708872320e2p5));
}

TEST_F(LlvmLibcExpm1Test, UnderflowBoundary) {
#ifndef LIBC_MATH_HAS_NO_EXCEPT
  constexpr int IEEE_EXCEPT =
      FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW | FE_INEXACT;
#endif // !LIBC_MATH_HAS_NO_EXCEPT
  // expm1(+min_normal) > min_normal: never underflows.
  libc_errno = 0;
  LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
  EXPECT_FP_EQ(min_normal, LIBC_NAMESPACE::expm1(min_normal));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
  if (math_errhandling & MATH_ERREXCEPT) {
    EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT), FE_INEXACT);
  }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
  EXPECT_MATH_ERRNO(0);

  // |expm1(-min_normal)| < min_normal, but rounds to -min_normal in
  // FE_TONEAREST.
  libc_errno = 0;
  LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
  EXPECT_FP_EQ(-min_normal, LIBC_NAMESPACE::expm1(-min_normal));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
  if (math_errhandling & MATH_ERREXCEPT) {
    int expected_exc = LIBC_NAMESPACE::fputil::UNDERFLOW_AFTER_ROUNDING
                           ? FE_INEXACT
                           : (FE_UNDERFLOW | FE_INEXACT);
    EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT), expected_exc);
  }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
  EXPECT_MATH_ERRNO(LIBC_NAMESPACE::fputil::UNDERFLOW_AFTER_ROUNDING ? 0
                                                                     : ERANGE);
}

#ifdef LIBC_TEST_FTZ_DAZ

using namespace LIBC_NAMESPACE::testing;

TEST_F(LlvmLibcExpm1Test, FTZMode) {
  ModifyMXCSR mxcsr(FTZ);

  EXPECT_FP_EQ(0.0, LIBC_NAMESPACE::expm1(min_denormal));
  EXPECT_FP_EQ(0.0, LIBC_NAMESPACE::expm1(max_denormal));
}

TEST_F(LlvmLibcExpm1Test, DAZMode) {
  ModifyMXCSR mxcsr(DAZ);

  EXPECT_FP_EQ(0.0, LIBC_NAMESPACE::expm1(min_denormal));
  EXPECT_FP_EQ(0.0, LIBC_NAMESPACE::expm1(max_denormal));
}

TEST_F(LlvmLibcExpm1Test, FTZDAZMode) {
  ModifyMXCSR mxcsr(FTZ | DAZ);

  EXPECT_FP_EQ(0.0, LIBC_NAMESPACE::expm1(min_denormal));
  EXPECT_FP_EQ(0.0, LIBC_NAMESPACE::expm1(max_denormal));
}

#endif
