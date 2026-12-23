//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains smoke tests for log1pf.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "hdr/math_macros.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/math/log1pf_double_eval.h"
#include "src/math/log1pf.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"

class Log1pfTest : public LIBC_NAMESPACE::testing::FPTest<float> {
public:
  void test_special_numbers(float (*func)(float),
                            bool check_snan_invalid = false,
                            bool check_exception_and_errno = true,
                            bool check_errno = true) {
    const float neg_sNaN = LIBC_NAMESPACE::testing::opaque(
        FPBits::signaling_nan(Sign::NEG).get_val());
    if (check_snan_invalid) {
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN), FE_INVALID);
      if (check_errno)
        EXPECT_MATH_ERRNO(0);
      EXPECT_TRUE(FPBits(func(sNaN)).is_quiet_nan());

      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(neg_sNaN), FE_INVALID);
      if (check_errno)
        EXPECT_MATH_ERRNO(0);
      EXPECT_TRUE(FPBits(func(neg_sNaN)).is_quiet_nan());
    } else {
      EXPECT_FP_EQ(aNaN, func(sNaN));
      if (check_errno)
        EXPECT_MATH_ERRNO(0);
    }

    EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(aNaN), 0);
    if (check_errno)
      EXPECT_MATH_ERRNO(0);
    EXPECT_FP_EQ_WITH_EXCEPTION(neg_aNaN, func(neg_aNaN), 0);
    if (check_errno)
      EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_ALL_ROUNDING(inf, func(inf));
    if (check_errno)
      EXPECT_MATH_ERRNO(0);

    if (check_exception_and_errno) {
      EXPECT_FP_IS_NAN_WITH_EXCEPTION(func(neg_inf), FE_INVALID);
      EXPECT_MATH_ERRNO(EDOM);
      EXPECT_FP_EQ_WITH_EXCEPTION(neg_inf, func(-1.0f), FE_DIVBYZERO);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_IS_NAN_WITH_EXCEPTION(func(-2.0f), FE_INVALID);
      EXPECT_MATH_ERRNO(EDOM);
    } else {
      EXPECT_FP_IS_NAN(func(neg_inf));
      EXPECT_FP_EQ_ALL_ROUNDING(neg_inf, func(-1.0f));
      EXPECT_FP_IS_NAN(func(-2.0f));
    }

    EXPECT_FP_EQ(zero, func(0.0f));
    EXPECT_FP_EQ(neg_zero, func(-0.0f));
  }

  void test_underflow_boundary(float (*func)(float)) {
#ifndef LIBC_MATH_HAS_NO_EXCEPT
    constexpr int IEEE_EXCEPT =
        FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW | FE_INEXACT;
#endif // !LIBC_MATH_HAS_NO_EXCEPT
    libc_errno = 0;
    LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
    volatile float neg_min = -min_normal;
    EXPECT_FP_EQ(-min_normal, func(neg_min));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
    if (math_errhandling & MATH_ERREXCEPT) {
      EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT), FE_INEXACT);
    }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
    EXPECT_MATH_ERRNO(0);

    libc_errno = 0;
    LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
    volatile float pos_min = min_normal;
    EXPECT_FP_EQ(min_normal, func(pos_min));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
    if (math_errhandling & MATH_ERREXCEPT) {
      int expected_exc = LIBC_NAMESPACE::fputil::UNDERFLOW_AFTER_ROUNDING
                             ? FE_INEXACT
                             : (FE_UNDERFLOW | FE_INEXACT);
      EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT), expected_exc);
    }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
    EXPECT_MATH_ERRNO(
        LIBC_NAMESPACE::fputil::UNDERFLOW_AFTER_ROUNDING ? 0 : ERANGE);
  }

#ifdef LIBC_TEST_FTZ_DAZ
  void test_ftz(float (*func)(float), bool uses_fpu) {
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::FTZ);
    volatile float d = min_denormal;
    EXPECT_FP_EQ(uses_fpu ? 0.0f : min_denormal, func(d));
  }

  void test_daz(float (*func)(float), bool uses_fpu) {
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::DAZ);
    volatile float d = min_denormal;
    EXPECT_FP_EQ(uses_fpu ? 0.0f : min_denormal, func(d));
  }

  void test_ftzdaz(float (*func)(float), bool uses_fpu) {
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::FTZ |
                                               LIBC_NAMESPACE::testing::DAZ);
    volatile float d = min_denormal;
    EXPECT_FP_EQ(uses_fpu ? 0.0f : min_denormal, func(d));
  }
#endif // LIBC_TEST_FTZ_DAZ
};

#ifdef LIBC_TEST_FTZ_DAZ
#define LIST_LOG1PF_FTZ_DAZ_TESTS(suffix, func, uses_fpu)                      \
  TEST_F(LlvmLibcLog1pfTest##suffix, FTZMode) { test_ftz(&func, uses_fpu); }   \
  TEST_F(LlvmLibcLog1pfTest##suffix, DAZMode) { test_daz(&func, uses_fpu); }   \
  TEST_F(LlvmLibcLog1pfTest##suffix, FTZDAZMode) {                             \
    test_ftzdaz(&func, uses_fpu);                                              \
  }
#else // !LIBC_TEST_FTZ_DAZ
#define LIST_LOG1PF_FTZ_DAZ_TESTS(suffix, func, uses_fpu)
#endif // LIBC_TEST_FTZ_DAZ

#define LIST_LOG1PF_TESTS(suffix, func, check_snan_invalid,                    \
                          check_exception_and_errno, check_errno, uses_fpu)    \
  using LlvmLibcLog1pfTest##suffix = Log1pfTest;                               \
  TEST_F(LlvmLibcLog1pfTest##suffix, SpecialNumbers) {                         \
    test_special_numbers(&func, check_snan_invalid, check_exception_and_errno, \
                         check_errno);                                         \
  }                                                                            \
  TEST_F(LlvmLibcLog1pfTest##suffix, UnderflowBoundary) {                      \
    test_underflow_boundary(&func);                                            \
  }                                                                            \
  LIST_LOG1PF_FTZ_DAZ_TESTS(suffix, func, uses_fpu)

LIST_LOG1PF_TESTS(Default, LIBC_NAMESPACE::log1pf, /*check_snan_invalid=*/true,
                  /*check_exception_and_errno=*/true, /*check_errno=*/true,
                  /*uses_fpu=*/true)
LIST_LOG1PF_TESTS(DoubleEval, LIBC_NAMESPACE::math::double_eval::log1pf,
                  /*check_snan_invalid=*/true,
                  /*check_exception_and_errno=*/true, /*check_errno=*/true,
                  /*uses_fpu=*/true)
