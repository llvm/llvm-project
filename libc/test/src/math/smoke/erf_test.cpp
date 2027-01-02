//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains smoke tests for erf.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "hdr/math_macros.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/erf_double_eval.h"
#include "src/__support/math/erf_double_eval_fast.h"
#include "src/__support/math/erf_double_eval_small.h"
#include "src/__support/sign.h"
#include "src/math/erf.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"

LIBC_NOINLINE double erf_double_eval(double x) {
  return LIBC_NAMESPACE::math::double_eval::erf(x);
}

LIBC_NOINLINE double erf_double_eval_fast(double x) {
  return LIBC_NAMESPACE::math::double_eval_fast::erf(x);
}

LIBC_NOINLINE double erf_double_eval_small(double x) {
  return LIBC_NAMESPACE::math::double_eval_small::erf(x);
}

class ErfTest : public LIBC_NAMESPACE::testing::FPTest<double> {
public:
  void test_special_numbers(double (*func)(double)) {
    const double neg_sNaN = LIBC_NAMESPACE::testing::opaque(
        FPBits::signaling_nan(LIBC_NAMESPACE::Sign::NEG).get_val());

    EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN), FE_INVALID);
    EXPECT_MATH_ERRNO(0);
    EXPECT_TRUE(FPBits(func(sNaN)).is_quiet_nan());

    EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(neg_sNaN), FE_INVALID);
    EXPECT_MATH_ERRNO(0);
    EXPECT_TRUE(FPBits(func(neg_sNaN)).is_quiet_nan());

    EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(aNaN), 0);
    EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_WITH_EXCEPTION(neg_aNaN, func(neg_aNaN), 0);
    EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_ALL_ROUNDING(1.0, func(inf));
    EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_ALL_ROUNDING(-1.0, func(neg_inf));
    EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_ALL_ROUNDING(0.0, func(0.0));
    EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_ALL_ROUNDING(-0.0, func(-0.0));
    EXPECT_MATH_ERRNO(0);
  }

  void test_saturation(double (*func)(double)) {
    // x = 0x1.fffffffffffffp+1023 (max_normal)
    EXPECT_FP_EQ_ALL_ROUNDING(
        1.0, 1.0, 0x1.fffffffffffffp-1, 0x1.fffffffffffffp-1,
        func(FPBits(uint64_t(0x7fef'ffff'ffff'ffff)).get_val()));
    EXPECT_MATH_ERRNO(0);

    // x = 0x1.7afb48dc96627p+2 (smallest positive input that saturates to 1.0
    // in FE_TONEAREST)
    EXPECT_FP_EQ_ALL_ROUNDING(
        1.0, 1.0, 0x1.fffffffffffffp-1, 0x1.fffffffffffffp-1,
        func(FPBits(uint64_t(0x4017'afb4'8dc9'6627)).get_val()));
    EXPECT_MATH_ERRNO(0);

    // x = -0x1.7afb48dc96627p+2 (largest negative input that saturates to -1.0
    // in FE_TONEAREST)
    EXPECT_FP_EQ_ALL_ROUNDING(
        -1.0, -0x1.fffffffffffffp-1, -1.0, -0x1.fffffffffffffp-1,
        func(FPBits(uint64_t(0xc017'afb4'8dc9'6627)).get_val()));
    EXPECT_MATH_ERRNO(0);
  }

  void test_underflow(double (*func)(double)) {
    EXPECT_FP_EQ_WITH_EXCEPTION(min_denormal, func(min_denormal), FE_UNDERFLOW);
    EXPECT_MATH_ERRNO(ERANGE);

    EXPECT_FP_EQ_WITH_EXCEPTION(-min_denormal, func(-min_denormal),
                                FE_UNDERFLOW);
    EXPECT_MATH_ERRNO(ERANGE);

    // At x = 0x1.c5bf891b4ef6ap-1023,
    //   erf(x) = 2^-1022 - 0.73878... * 2^-1075.
    // It satisfies tininess before rounding in all modes, and tininess after
    // rounding in FE_TONEAREST, FE_TOWARDZERO, and toward-zero directed
    // rounding, while away-from-zero directed rounding reaches 2^-1022 without
    // underflow when UNDERFLOW_AFTER_ROUNDING is true.
    constexpr double BOUND = 0x1.c5bf891b4ef6ap-1023;
    constexpr double ABOVE_BOUND = 0x1.c5bf891b4ef6cp-1023;
#ifndef LIBC_MATH_HAS_NO_EXCEPT
    constexpr int IEEE_EXCEPT =
        FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW | FE_INEXACT;
#endif // !LIBC_MATH_HAS_NO_EXCEPT

    auto check_case = [&](double x, double expected, int expected_exc,
                          int expected_err) {
      libc_errno = 0;
      LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
      volatile double vx = x;
      EXPECT_FP_EQ(expected, func(vx));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
      if (math_errhandling & MATH_ERREXCEPT) {
        EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT),
                  expected_exc);
      }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
      EXPECT_MATH_ERRNO(expected_err);
    };

    // FE_TONEAREST: BOUND rounds to +-min_normal (underflows both before and
    // after rounding), while ABOVE_BOUND rounds to +-(min_normal + 1 ulp) with
    // no underflow. Small normals must not raise spurious FE_UNDERFLOW.
    check_case(BOUND, min_normal, FE_UNDERFLOW | FE_INEXACT, ERANGE);
    check_case(-BOUND, -min_normal, FE_UNDERFLOW | FE_INEXACT, ERANGE);
    check_case(ABOVE_BOUND, 0x1.0000000000001p-1022, FE_INEXACT, 0);
    check_case(-ABOVE_BOUND, -0x1.0000000000001p-1022, FE_INEXACT, 0);
    check_case(0x1.0p-1019, 0x1.20dd750429b6dp-1019, FE_INEXACT, 0);
    check_case(-0x1.0p-1019, -0x1.20dd750429b6dp-1019, FE_INEXACT, 0);
    check_case(0x1.0p-1000, 0x1.20dd750429b6dp-1000, FE_INEXACT, 0);
    check_case(-0x1.0p-1000, -0x1.20dd750429b6dp-1000, FE_INEXACT, 0);

#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    int away_exc = LIBC_NAMESPACE::fputil::UNDERFLOW_AFTER_ROUNDING
                       ? FE_INEXACT
                       : (FE_UNDERFLOW | FE_INEXACT);
    int away_err =
        LIBC_NAMESPACE::fputil::UNDERFLOW_AFTER_ROUNDING ? 0 : ERANGE;

    if (LIBC_NAMESPACE::fputil::testing::ForceRoundingMode r(
            LIBC_NAMESPACE::fputil::testing::RoundingMode::Upward);
        r.success) {
      check_case(BOUND, min_normal, away_exc, away_err);
      check_case(-BOUND, -max_denormal, FE_UNDERFLOW | FE_INEXACT, ERANGE);
    }
    if (LIBC_NAMESPACE::fputil::testing::ForceRoundingMode r(
            LIBC_NAMESPACE::fputil::testing::RoundingMode::Downward);
        r.success) {
      check_case(BOUND, max_denormal, FE_UNDERFLOW | FE_INEXACT, ERANGE);
      check_case(-BOUND, -min_normal, away_exc, away_err);
    }
    if (LIBC_NAMESPACE::fputil::testing::ForceRoundingMode r(
            LIBC_NAMESPACE::fputil::testing::RoundingMode::TowardZero);
        r.success) {
      check_case(BOUND, max_denormal, FE_UNDERFLOW | FE_INEXACT, ERANGE);
      check_case(-BOUND, -max_denormal, FE_UNDERFLOW | FE_INEXACT, ERANGE);
    }
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  }

  void test_accurate_pass(double (*func)(double)) {
    // Hardest-to-round double input (114 bits): x = 0x1.51f3182edb17ap-36.
    EXPECT_FP_EQ_WITH_EXCEPTION(0x1.7d55d48a2fd8dp-36,
                                func(0x1.51f3182edb17ap-36), FE_INEXACT);
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.7d55d48a2fd8dp-36, 0x1.7d55d48a2fd8dp-36,
                              0x1.7d55d48a2fd8cp-36, 0x1.7d55d48a2fd8cp-36,
                              func(0x1.51f3182edb17ap-36));
    EXPECT_MATH_ERRNO(0);

    // Hard-to-round input in [1/8, 6) using the 128-bit accurate path:
    EXPECT_FP_EQ_WITH_EXCEPTION(0x1.1286b4413a63bp-2,
                                func(0x1.f01f079ee1dfap-3), FE_INEXACT);
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.1286b4413a63bp-2, 0x1.1286b4413a63cp-2,
                              0x1.1286b4413a63bp-2, 0x1.1286b4413a63bp-2,
                              func(0x1.f01f079ee1dfap-3));
    EXPECT_MATH_ERRNO(0);

    // Last non-saturating input x = 0x1.7afb48dc96626p+2:
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.fffffffffffffp-1, 1.0, 0x1.fffffffffffffp-1,
                              0x1.fffffffffffffp-1, func(0x1.7afb48dc96626p+2));
    EXPECT_MATH_ERRNO(0);
  }

#ifdef LIBC_TEST_FTZ_DAZ
  void test_ftz(double (*func)(double)) {
    EXPECT_FP_EQ(zero, func(min_denormal));
    EXPECT_FP_EQ(neg_zero, func(-min_denormal));
    // (2 / sqrt(pi)) * max_denormal > min_normal, so FTZ without DAZ preserves
    // the normal result:
    EXPECT_FP_EQ(0x1.20dd750429b6cp-1022, func(max_denormal));
    EXPECT_FP_EQ(-0x1.20dd750429b6cp-1022, func(-max_denormal));
  }

  void test_daz(double (*func)(double)) {
    EXPECT_FP_EQ(zero, func(min_denormal));
    EXPECT_FP_EQ(neg_zero, func(-min_denormal));
    EXPECT_FP_EQ(zero, func(max_denormal));
    EXPECT_FP_EQ(neg_zero, func(-max_denormal));
  }
#endif // LIBC_TEST_FTZ_DAZ
};

#ifdef LIBC_TEST_FTZ_DAZ
#define LIST_ERF_FTZ_DAZ_TESTS(suffix, func)                                   \
  TEST_F(LlvmLibcErfTest##suffix, FTZMode) {                                   \
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::FTZ);  \
    test_ftz(&func);                                                           \
  }                                                                            \
  TEST_F(LlvmLibcErfTest##suffix, DAZMode) {                                   \
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::DAZ);  \
    test_daz(&func);                                                           \
  }                                                                            \
  TEST_F(LlvmLibcErfTest##suffix, FTZDAZMode) {                                \
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::FTZ |  \
                                               LIBC_NAMESPACE::testing::DAZ);  \
    test_daz(&func);                                                           \
  }
#else // !LIBC_TEST_FTZ_DAZ
#define LIST_ERF_FTZ_DAZ_TESTS(suffix, func)
#endif // LIBC_TEST_FTZ_DAZ

#define LIST_ERF_TESTS(suffix, func, check_cr)                                 \
  using LlvmLibcErfTest##suffix = ErfTest;                                     \
  TEST_F(LlvmLibcErfTest##suffix, SpecialNumbers) {                            \
    test_special_numbers(&func);                                               \
  }                                                                            \
  TEST_F(LlvmLibcErfTest##suffix, Saturation) { test_saturation(&func); }      \
  TEST_F(LlvmLibcErfTest##suffix, Underflow) { test_underflow(&func); }        \
  TEST_F(LlvmLibcErfTest##suffix, AccuratePass) {                              \
    if (check_cr)                                                              \
      test_accurate_pass(&func);                                               \
  }                                                                            \
  LIST_ERF_FTZ_DAZ_TESTS(suffix, func)                                         \
  static_assert(true, "Require semicolon.")

#ifdef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
#define DEFAULT_IS_CR false
#else
#define DEFAULT_IS_CR true
#endif // LIBC_MATH_HAS_SKIP_ACCURATE_PASS

LIST_ERF_TESTS(Default, LIBC_NAMESPACE::erf, /*check_cr=*/DEFAULT_IS_CR);
LIST_ERF_TESTS(DoubleEval, erf_double_eval, /*check_cr=*/true);
LIST_ERF_TESTS(DoubleEvalFast, erf_double_eval_fast, /*check_cr=*/false);
LIST_ERF_TESTS(DoubleEvalSmall, erf_double_eval_small, /*check_cr=*/false);
