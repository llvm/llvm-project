//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Smoke tests for acos.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "hdr/math_macros.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/acos_double_eval.h"
#include "src/__support/math/acos_double_eval_fast.h"
#include "src/math/acos.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"

LIBC_NOINLINE double acos_double_eval(double x) {
  return LIBC_NAMESPACE::math::double_eval::acos(x);
}

LIBC_NOINLINE double acos_double_eval_fast(double x) {
  return LIBC_NAMESPACE::math::double_eval_fast::acos(x);
}

LIBC_NOINLINE double acos_double_eval_small(double x) {
  return LIBC_NAMESPACE::math::double_eval_small::acos(x);
}

class AcosTest : public LIBC_NAMESPACE::testing::FPTest<double> {
public:
  void test_special_numbers(double (*func)(double)) {
    const double neg_sNaN = LIBC_NAMESPACE::testing::opaque(
        FPBits(FPBits::signaling_nan().uintval() | FPBits::SIGN_MASK)
            .get_val());

    EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN), FE_INVALID);
    EXPECT_MATH_ERRNO(0);
    EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(neg_sNaN), FE_INVALID);
    EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_ALL_ROUNDING(aNaN, func(aNaN));
    EXPECT_MATH_ERRNO(0);
    EXPECT_FP_EQ(0x1.921fb54442d18p0, func(zero));
    EXPECT_FP_EQ(0x1.921fb54442d18p0, func(neg_zero));

    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(aNaN, func(inf), FE_INVALID);
    EXPECT_MATH_ERRNO(EDOM);
    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(aNaN, func(neg_inf), FE_INVALID);
    EXPECT_MATH_ERRNO(EDOM);
    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(aNaN, func(2.0), FE_INVALID);
    EXPECT_MATH_ERRNO(EDOM);
    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(aNaN, func(-2.0), FE_INVALID);
    EXPECT_MATH_ERRNO(EDOM);

    EXPECT_FP_EQ_ALL_ROUNDING(zero, func(1.0));
    EXPECT_FP_EQ(0x1.921fb54442d18p1, func(-1.0));
    EXPECT_FP_EQ(0x1.921fb54442d18p0, func(0x1.0p-54));
  }

  void test_small_inputs_cr(double (*func)(double)) {
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.921fb54442d18p+0, 0x1.921fb54442d19p+0,
                              0x1.921fb54442d18p+0, 0x1.921fb54442d18p+0,
                              func(zero));
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.921fb54442d18p+0, 0x1.921fb54442d19p+0,
                              0x1.921fb54442d18p+0, 0x1.921fb54442d18p+0,
                              func(neg_zero));
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.921fb54442d18p+0, 0x1.921fb54442d19p+0,
                              0x1.921fb54442d18p+0, 0x1.921fb54442d18p+0,
                              func(min_denormal));
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.921fb54442d18p+0, 0x1.921fb54442d19p+0,
                              0x1.921fb54442d18p+0, 0x1.921fb54442d18p+0,
                              func(-min_denormal));
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.921fb54442d18p+0, 0x1.921fb54442d19p+0,
                              0x1.921fb54442d18p+0, 0x1.921fb54442d18p+0,
                              func(min_normal));
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.921fb54442d18p+0, 0x1.921fb54442d19p+0,
                              0x1.921fb54442d18p+0, 0x1.921fb54442d18p+0,
                              func(-min_normal));

#ifndef LIBC_MATH_HAS_NO_EXCEPT
    if (math_errhandling & MATH_ERREXCEPT) {
      LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
      EXPECT_FP_EQ(0x1.921fb54442d18p+0, func(min_denormal));
      EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(FE_ALL_EXCEPT), FE_INEXACT);

      LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
      EXPECT_FP_EQ(zero, func(1.0));
      EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(FE_ALL_EXCEPT), 0);

      // Regression against spurious FE_INVALID in frac128_sqrt_norm when
      // 1 - x^2 rounds to 1.0 in double (|x| <= 2^-33).
      LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
      EXPECT_FP_EQ(0x1.921fb54443758p+0, func(-0x1.48072cece675dp-41));
      EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(FE_ALL_EXCEPT), FE_INEXACT);
    }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
  }

  void test_hard_to_round(double (*func)(double)) {
    // Small-argument thresholds (acos(x) crosses PI_OVER_2.hi and +ulp/2):
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.921fb54442d18p+0, 0x1.921fb54442d19p+0,
                              0x1.921fb54442d18p+0, 0x1.921fb54442d18p+0,
                              func(0x1.cb3b399d747f2p-55));
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.921fb54442d18p+0, 0x1.921fb54442d19p+0,
                              0x1.921fb54442d18p+0, 0x1.921fb54442d18p+0,
                              func(-0x1.cb3b399d747f2p-55));
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.921fb54442d19p+0, 0x1.921fb54442d19p+0,
                              0x1.921fb54442d18p+0, 0x1.921fb54442d18p+0,
                              func(-0x1.cb3b399d747f3p-55));
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.921fb54442d18p+0, 0x1.921fb54442d18p+0,
                              0x1.921fb54442d17p+0, 0x1.921fb54442d17p+0,
                              func(0x1.1a62633145c07p-54));

    // Endpoint -1.0:
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.921fb54442d18p+1, 0x1.921fb54442d19p+1,
                              0x1.921fb54442d18p+1, 0x1.921fb54442d18p+1,
                              func(-1.0));

    // Hardest-to-round inputs from CORE-MATH acos.wc:
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.91e006d41d8d9p+0, 0x1.91e006d41d8d9p+0,
                              0x1.91e006d41d8d8p+0, 0x1.91e006d41d8d8p+0,
                              func(0x1.fd737be914578p-11));
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.7cdacb6bbe707p+0, 0x1.7cdacb6bbe708p+0,
                              0x1.7cdacb6bbe707p+0, 0x1.7cdacb6bbe707p+0,
                              func(0x1.53ea6c7255e88p-4));
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.c8a538ae83d1fp-1, 0x1.c8a538ae83d2p-1,
                              0x1.c8a538ae83d1fp-1, 0x1.c8a538ae83d1fp-1,
                              func(0x1.4182199998587p-1));
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.7b46c8ef81685p+1, 0x1.7b46c8ef81686p+1,
                              0x1.7b46c8ef81685p+1, 0x1.7b46c8ef81685p+1,
                              func(-0x1.f7dd87f7cd608p-1));
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.8000000000024p-22, 0x1.8000000000025p-22,
                              0x1.8000000000024p-22, 0x1.8000000000024p-22,
                              func(0x1.ffffffffffdcp-1));
  }

#ifdef LIBC_TEST_FTZ_DAZ
  void test_ftz(double (*func)(double)) {
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::FTZ);
    volatile double d = min_denormal;
    EXPECT_FP_EQ(0x1.921fb54442d18p0, func(d));
    volatile double one = 1.0;
    EXPECT_FP_EQ(0.0, func(one));
    volatile double neg_one = -1.0;
    EXPECT_FP_EQ(0x1.921fb54442d18p1, func(neg_one));
  }

  void test_daz(double (*func)(double)) {
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::DAZ);
    volatile double d = min_denormal;
    EXPECT_FP_EQ(0x1.921fb54442d18p0, func(d));
    volatile double one = 1.0;
    EXPECT_FP_EQ(0.0, func(one));
    volatile double neg_one = -1.0;
    EXPECT_FP_EQ(0x1.921fb54442d18p1, func(neg_one));
  }

  void test_ftzdaz(double (*func)(double)) {
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::FTZ |
                                               LIBC_NAMESPACE::testing::DAZ);
    volatile double d = min_denormal;
    EXPECT_FP_EQ(0x1.921fb54442d18p0, func(d));
    volatile double one = 1.0;
    EXPECT_FP_EQ(0.0, func(one));
    volatile double neg_one = -1.0;
    EXPECT_FP_EQ(0x1.921fb54442d18p1, func(neg_one));
  }
#endif // LIBC_TEST_FTZ_DAZ
};

#define LIST_ACOS_TESTS(suffix, func)                                          \
  using LlvmLibcAcosTest##suffix = AcosTest;                                   \
  TEST_F(LlvmLibcAcosTest##suffix, SpecialNumbers) {                           \
    test_special_numbers(&func);                                               \
  }                                                                            \
  static_assert(true, "Require semicolon.")

LIST_ACOS_TESTS(Default, LIBC_NAMESPACE::acos);
LIST_ACOS_TESTS(DoubleEval, acos_double_eval);
LIST_ACOS_TESTS(DoubleEvalFast, acos_double_eval_fast);
LIST_ACOS_TESTS(DoubleEvalSmall, acos_double_eval_small);

#if !defined(LIBC_MATH_HAS_SKIP_ACCURATE_PASS) &&                              \
    !defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY)
TEST_F(LlvmLibcAcosTestDefault, SmallInputs) {
  test_small_inputs_cr(&LIBC_NAMESPACE::acos);
}
TEST_F(LlvmLibcAcosTestDefault, HardToRound) {
  test_hard_to_round(&LIBC_NAMESPACE::acos);
}
#ifdef LIBC_TEST_FTZ_DAZ
TEST_F(LlvmLibcAcosTestDefault, FTZMode) { test_ftz(&LIBC_NAMESPACE::acos); }
TEST_F(LlvmLibcAcosTestDefault, DAZMode) { test_daz(&LIBC_NAMESPACE::acos); }
TEST_F(LlvmLibcAcosTestDefault, FTZDAZMode) {
  test_ftzdaz(&LIBC_NAMESPACE::acos);
}
#endif // LIBC_TEST_FTZ_DAZ
#endif // !LIBC_MATH_HAS_SKIP_ACCURATE_PASS &&
       // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY

#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
TEST_F(LlvmLibcAcosTestDoubleEval, SmallInputs) {
  test_small_inputs_cr(&acos_double_eval);
}
TEST_F(LlvmLibcAcosTestDoubleEval, HardToRound) {
  test_hard_to_round(&acos_double_eval);
}
#ifdef LIBC_TEST_FTZ_DAZ
TEST_F(LlvmLibcAcosTestDoubleEval, FTZMode) { test_ftz(&acos_double_eval); }
TEST_F(LlvmLibcAcosTestDoubleEval, DAZMode) { test_daz(&acos_double_eval); }
TEST_F(LlvmLibcAcosTestDoubleEval, FTZDAZMode) {
  test_ftzdaz(&acos_double_eval);
}
#endif // LIBC_TEST_FTZ_DAZ
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
