//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Smoke tests for asin.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "hdr/math_macros.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/asin_double_eval.h"
#include "src/__support/math/asin_double_eval_fast.h"
#include "src/math/asin.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"

LIBC_NOINLINE double asin_double_eval(double x) {
  return LIBC_NAMESPACE::math::double_eval::asin(x);
}

LIBC_NOINLINE double asin_double_eval_fast(double x) {
  return LIBC_NAMESPACE::math::double_eval_fast::asin(x);
}

LIBC_NOINLINE double asin_double_eval_small(double x) {
  return LIBC_NAMESPACE::math::double_eval_small::asin(x);
}

class AsinTest : public LIBC_NAMESPACE::testing::FPTest<double> {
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
    EXPECT_FP_EQ_ALL_ROUNDING(zero, func(zero));
    EXPECT_FP_EQ_ALL_ROUNDING(neg_zero, func(neg_zero));

    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(aNaN, func(inf), FE_INVALID);
    EXPECT_MATH_ERRNO(EDOM);
    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(aNaN, func(neg_inf), FE_INVALID);
    EXPECT_MATH_ERRNO(EDOM);
    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(aNaN, func(2.0), FE_INVALID);
    EXPECT_MATH_ERRNO(EDOM);
    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(aNaN, func(-2.0), FE_INVALID);
    EXPECT_MATH_ERRNO(EDOM);

    EXPECT_FP_EQ(0x1.921fb54442d18p0, func(1.0));
    EXPECT_FP_EQ(-0x1.921fb54442d18p0, func(-1.0));
  }

  void test_small_inputs_cr(double (*func)(double)) {
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.fe48bdeead11fp-1017, 0x1.fe48bdeead120p-1017,
                              0x1.fe48bdeead11fp-1017, 0x1.fe48bdeead11fp-1017,
                              func(0x1.fe48bdeead11fp-1017));
    EXPECT_FP_EQ_ALL_ROUNDING(
        -0x1.fe48bdeead11fp-1017, -0x1.fe48bdeead11fp-1017,
        -0x1.fe48bdeead120p-1017, -0x1.fe48bdeead11fp-1017,
        func(-0x1.fe48bdeead11fp-1017));
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.fffffffffffffp-969, 0x1.0p-968,
                              0x1.fffffffffffffp-969, 0x1.fffffffffffffp-969,
                              func(0x1.fffffffffffffp-969));
    EXPECT_FP_EQ_ALL_ROUNDING(-0x1.fffffffffffffp-969, -0x1.fffffffffffffp-969,
                              -0x1.0p-968, -0x1.fffffffffffffp-969,
                              func(-0x1.fffffffffffffp-969));
    EXPECT_FP_EQ_ALL_ROUNDING(min_normal, 0x1.0000000000001p-1022, min_normal,
                              min_normal, func(min_normal));
    EXPECT_FP_EQ_ALL_ROUNDING(-min_normal, -min_normal,
                              -0x1.0000000000001p-1022, -min_normal,
                              func(-min_normal));
    EXPECT_FP_EQ_ALL_ROUNDING(max_denormal, min_normal, max_denormal,
                              max_denormal, func(max_denormal));
    EXPECT_FP_EQ_ALL_ROUNDING(-max_denormal, -max_denormal, -min_normal,
                              -max_denormal, func(-max_denormal));
    EXPECT_FP_EQ_ALL_ROUNDING(min_denormal, 0x0.0000000000002p-1022,
                              min_denormal, min_denormal, func(min_denormal));
    EXPECT_FP_EQ_ALL_ROUNDING(-min_denormal, -min_denormal,
                              -0x0.0000000000002p-1022, -min_denormal,
                              func(-min_denormal));

    EXPECT_FP_EQ_WITH_EXCEPTION(min_denormal, func(min_denormal),
                                FE_UNDERFLOW | FE_INEXACT);
    EXPECT_FP_EQ_WITH_EXCEPTION(max_denormal, func(max_denormal),
                                FE_UNDERFLOW | FE_INEXACT);
#ifndef LIBC_MATH_HAS_NO_EXCEPT
    if (math_errhandling & MATH_ERREXCEPT) {
      LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
      EXPECT_FP_EQ(min_normal, func(min_normal));
      EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(FE_ALL_EXCEPT), FE_INEXACT);

      LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
      EXPECT_FP_EQ(0x1.fe48bdeead11fp-1017, func(0x1.fe48bdeead11fp-1017));
      EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(FE_ALL_EXCEPT), FE_INEXACT);
    }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
  }

  void test_hard_to_round(double (*func)(double)) {
    // Small-argument threshold (|asin(x)| - |x| crosses ulp(x) / 2):
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.7137449123ef5p-26, 0x1.7137449123ef6p-26,
                              0x1.7137449123ef5p-26, 0x1.7137449123ef5p-26,
                              func(0x1.7137449123ef5p-26));
    EXPECT_FP_EQ_ALL_ROUNDING(-0x1.7137449123ef5p-26, -0x1.7137449123ef5p-26,
                              -0x1.7137449123ef6p-26, -0x1.7137449123ef5p-26,
                              func(-0x1.7137449123ef5p-26));
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.7137449123ef7p-26, 0x1.7137449123ef7p-26,
                              0x1.7137449123ef6p-26, 0x1.7137449123ef6p-26,
                              func(0x1.7137449123ef6p-26));
    EXPECT_FP_EQ_ALL_ROUNDING(-0x1.7137449123ef7p-26, -0x1.7137449123ef6p-26,
                              -0x1.7137449123ef7p-26, -0x1.7137449123ef6p-26,
                              func(-0x1.7137449123ef6p-26));

    // Endpoints +-1.0:
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.921fb54442d18p+0, 0x1.921fb54442d19p+0,
                              0x1.921fb54442d18p+0, 0x1.921fb54442d18p+0,
                              func(1.0));
    EXPECT_FP_EQ_ALL_ROUNDING(-0x1.921fb54442d18p+0, -0x1.921fb54442d18p+0,
                              -0x1.921fb54442d19p+0, -0x1.921fb54442d18p+0,
                              func(-1.0));

    // Hardest-to-round inputs from CORE-MATH asin.wc:
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.e0000000001c2p-20, 0x1.e0000000001c2p-20,
                              0x1.e0000000001c1p-20, 0x1.e0000000001c1p-20,
                              func(0x1.dfffffffff02ep-20));
    EXPECT_FP_EQ_ALL_ROUNDING(-0x1.e0000000001c2p-20, -0x1.e0000000001c1p-20,
                              -0x1.e0000000001c2p-20, -0x1.e0000000001c1p-20,
                              func(-0x1.dfffffffff02ep-20));
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.fe767739d0f6dp-2, 0x1.fe767739d0f6ep-2,
                              0x1.fe767739d0f6dp-2, 0x1.fe767739d0f6dp-2,
                              func(0x1.e9950730c4696p-2));
    EXPECT_FP_EQ_ALL_ROUNDING(-0x1.fe767739d0f6dp-2, -0x1.fe767739d0f6dp-2,
                              -0x1.fe767739d0f6ep-2, -0x1.fe767739d0f6dp-2,
                              func(-0x1.e9950730c4696p-2));
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.29517ab4c132bp+0, 0x1.29517ab4c132bp+0,
                              0x1.29517ab4c132ap+0, 0x1.29517ab4c132ap+0,
                              func(0x1.d5b05a89d3e77p-1));
    EXPECT_FP_EQ_ALL_ROUNDING(-0x1.29517ab4c132bp+0, -0x1.29517ab4c132ap+0,
                              -0x1.29517ab4c132bp+0, -0x1.29517ab4c132ap+0,
                              func(-0x1.d5b05a89d3e77p-1));
  }

#ifdef LIBC_TEST_FTZ_DAZ
  void test_ftz(double (*func)(double)) {
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::FTZ);
    volatile double d = min_denormal;
    EXPECT_FP_EQ(0.0, func(d));
    volatile double one = 1.0;
    EXPECT_FP_EQ(0x1.921fb54442d18p0, func(one));
  }

  void test_daz(double (*func)(double)) {
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::DAZ);
    volatile double d = min_denormal;
    EXPECT_FP_EQ(0.0, func(d));
    volatile double one = 1.0;
    EXPECT_FP_EQ(0x1.921fb54442d18p0, func(one));
  }

  void test_ftzdaz(double (*func)(double)) {
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::FTZ |
                                               LIBC_NAMESPACE::testing::DAZ);
    volatile double d = min_denormal;
    EXPECT_FP_EQ(0.0, func(d));
    volatile double one = 1.0;
    EXPECT_FP_EQ(0x1.921fb54442d18p0, func(one));
  }
#endif // LIBC_TEST_FTZ_DAZ
};

#define LIST_ASIN_TESTS(suffix, func)                                          \
  using LlvmLibcAsinTest##suffix = AsinTest;                                   \
  TEST_F(LlvmLibcAsinTest##suffix, SpecialNumbers) {                           \
    test_special_numbers(&func);                                               \
  }                                                                            \
  static_assert(true, "Require semicolon.")

LIST_ASIN_TESTS(Default, LIBC_NAMESPACE::asin);
LIST_ASIN_TESTS(DoubleEval, asin_double_eval);
LIST_ASIN_TESTS(DoubleEvalFast, asin_double_eval_fast);
LIST_ASIN_TESTS(DoubleEvalSmall, asin_double_eval_small);

#if !defined(LIBC_MATH_HAS_SKIP_ACCURATE_PASS) &&                              \
    !defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY)
TEST_F(LlvmLibcAsinTestDefault, SmallInputs) {
  test_small_inputs_cr(&LIBC_NAMESPACE::asin);
}
TEST_F(LlvmLibcAsinTestDefault, HardToRound) {
  test_hard_to_round(&LIBC_NAMESPACE::asin);
}
#ifdef LIBC_TEST_FTZ_DAZ
TEST_F(LlvmLibcAsinTestDefault, FTZMode) { test_ftz(&LIBC_NAMESPACE::asin); }
TEST_F(LlvmLibcAsinTestDefault, DAZMode) { test_daz(&LIBC_NAMESPACE::asin); }
TEST_F(LlvmLibcAsinTestDefault, FTZDAZMode) {
  test_ftzdaz(&LIBC_NAMESPACE::asin);
}
#endif // LIBC_TEST_FTZ_DAZ
#endif // !LIBC_MATH_HAS_SKIP_ACCURATE_PASS &&
       // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY

#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
TEST_F(LlvmLibcAsinTestDoubleEval, SmallInputs) {
  test_small_inputs_cr(&asin_double_eval);
}
TEST_F(LlvmLibcAsinTestDoubleEval, HardToRound) {
  test_hard_to_round(&asin_double_eval);
}
#ifdef LIBC_TEST_FTZ_DAZ
TEST_F(LlvmLibcAsinTestDoubleEval, FTZMode) { test_ftz(&asin_double_eval); }
TEST_F(LlvmLibcAsinTestDoubleEval, DAZMode) { test_daz(&asin_double_eval); }
TEST_F(LlvmLibcAsinTestDoubleEval, FTZDAZMode) {
  test_ftzdaz(&asin_double_eval);
}
#endif // LIBC_TEST_FTZ_DAZ
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
