//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Smoke tests for atan.
///
//===----------------------------------------------------------------------===//

#include "hdr/fenv_macros.h"
#include "hdr/math_macros.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/atan_double_eval.h"
#include "src/__support/math/atan_double_eval_fast.h"
#include "src/math/atan.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"

LIBC_NOINLINE double atan_double_eval(double x) {
  return LIBC_NAMESPACE::math::double_eval::atan(x);
}

LIBC_NOINLINE double atan_double_eval_fast(double x) {
  return LIBC_NAMESPACE::math::double_eval_fast::atan(x);
}

LIBC_NOINLINE double atan_double_eval_small(double x) {
  return LIBC_NAMESPACE::math::double_eval_small::atan(x);
}

class AtanTest : public LIBC_NAMESPACE::testing::FPTest<double> {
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
    EXPECT_FP_EQ_ALL_ROUNDING(zero, func(zero));
    EXPECT_FP_EQ_ALL_ROUNDING(neg_zero, func(neg_zero));

    // atan(+-Inf) = +- pi/2.
    EXPECT_FP_EQ(0x1.921fb54442d18p0, func(inf));
    EXPECT_FP_EQ(-0x1.921fb54442d18p0, func(neg_inf));
    // atan(+-1) = +- pi/4.
    EXPECT_FP_EQ(0x1.921fb54442d18p-1, func(1.0));
    EXPECT_FP_EQ(-0x1.921fb54442d18p-1, func(-1.0));
  }

  void test_small_inputs_cr(double (*func)(double)) {
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.fe48bdeead11fp-1017, 0x1.fe48bdeead11fp-1017,
                              0x1.fe48bdeead11ep-1017, 0x1.fe48bdeead11ep-1017,
                              func(0x1.fe48bdeead11fp-1017));
    EXPECT_FP_EQ_ALL_ROUNDING(
        -0x1.fe48bdeead11fp-1017, -0x1.fe48bdeead11ep-1017,
        -0x1.fe48bdeead11fp-1017, -0x1.fe48bdeead11ep-1017,
        func(-0x1.fe48bdeead11fp-1017));
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.fffffffffffffp-969, 0x1.fffffffffffffp-969,
                              0x1.ffffffffffffep-969, 0x1.ffffffffffffep-969,
                              func(0x1.fffffffffffffp-969));
    EXPECT_FP_EQ_ALL_ROUNDING(-0x1.fffffffffffffp-969, -0x1.ffffffffffffep-969,
                              -0x1.fffffffffffffp-969, -0x1.ffffffffffffep-969,
                              func(-0x1.fffffffffffffp-969));
    EXPECT_FP_EQ_ALL_ROUNDING(min_normal, min_normal, max_denormal,
                              max_denormal, func(min_normal));
    EXPECT_FP_EQ_ALL_ROUNDING(-min_normal, -max_denormal, -min_normal,
                              -max_denormal, func(-min_normal));
    EXPECT_FP_EQ_ALL_ROUNDING(min_denormal, min_denormal, zero, zero,
                              func(min_denormal));
    EXPECT_FP_EQ_ALL_ROUNDING(-min_denormal, neg_zero, -min_denormal, neg_zero,
                              func(-min_denormal));

    EXPECT_FP_EQ_WITH_EXCEPTION(min_denormal, func(min_denormal),
                                FE_UNDERFLOW | FE_INEXACT);
    EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_DOWNWARD(
        max_denormal, func(min_normal), FE_UNDERFLOW | FE_INEXACT);
#ifndef LIBC_MATH_HAS_NO_EXCEPT
    if (math_errhandling & MATH_ERREXCEPT) {
      LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
      EXPECT_FP_EQ(0x1.fe48bdeead11fp-1017, func(0x1.fe48bdeead11fp-1017));
      EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(FE_ALL_EXCEPT), FE_INEXACT);
    }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
  }

  void test_hard_to_round(double (*func)(double)) {
    // Small-argument threshold (|x| - |atan(x)| crosses ulp(x^-) / 2):
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.d12ed0af1a27fp-27, 0x1.d12ed0af1a27fp-27,
                              0x1.d12ed0af1a27ep-27, 0x1.d12ed0af1a27ep-27,
                              func(0x1.d12ed0af1a27fp-27));
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.d12ed0af1a27fp-27, 0x1.d12ed0af1a280p-27,
                              0x1.d12ed0af1a27fp-27, 0x1.d12ed0af1a27fp-27,
                              func(0x1.d12ed0af1a280p-27));

    // Large-argument threshold (|atan(x)| crosses PI_OVER_2.hi):
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.921fb54442d18p+0, 0x1.921fb54442d18p+0,
                              0x1.921fb54442d17p+0, 0x1.921fb54442d17p+0,
                              func(0x1.d02967c31cdb4p+53));
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.921fb54442d18p+0, 0x1.921fb54442d19p+0,
                              0x1.921fb54442d18p+0, 0x1.921fb54442d18p+0,
                              func(0x1.d02967c31cdb5p+53));
    EXPECT_FP_EQ_ALL_ROUNDING(-0x1.921fb54442d18p+0, -0x1.921fb54442d18p+0,
                              -0x1.921fb54442d19p+0, -0x1.921fb54442d18p+0,
                              func(-0x1.d02967c31cdb5p+53));

    // 127-bit and 118-bit hardest-to-round inputs from CORE-MATH atan.wc:
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.dfffffffffc7cp-21, 0x1.dfffffffffc7dp-21,
                              0x1.dfffffffffc7cp-21, 0x1.dfffffffffc7cp-21,
                              func(0x1.e000000000546p-21));
    EXPECT_FP_EQ_ALL_ROUNDING(-0x1.dfffffffffc7cp-21, -0x1.dfffffffffc7cp-21,
                              -0x1.dfffffffffc7dp-21, -0x1.dfffffffffc7cp-21,
                              func(-0x1.e000000000546p-21));
    EXPECT_FP_EQ_ALL_ROUNDING(0x1.3970e827504c7p+0, 0x1.3970e827504c7p+0,
                              0x1.3970e827504c6p+0, 0x1.3970e827504c6p+0,
                              func(0x1.6298b5896ed3cp+1));
    EXPECT_FP_EQ_ALL_ROUNDING(-0x1.3970e827504c7p+0, -0x1.3970e827504c6p+0,
                              -0x1.3970e827504c7p+0, -0x1.3970e827504c6p+0,
                              func(-0x1.6298b5896ed3cp+1));
  }

#ifdef LIBC_TEST_FTZ_DAZ
  void test_ftz(double (*func)(double)) {
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::FTZ);
    volatile double d = min_denormal;
    EXPECT_FP_EQ(0.0, func(d));
    volatile double one = 1.0;
    EXPECT_FP_EQ(0x1.921fb54442d18p-1, func(one));
  }

  void test_daz(double (*func)(double)) {
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::DAZ);
    volatile double d = min_denormal;
    EXPECT_FP_EQ(0.0, func(d));
    volatile double one = 1.0;
    EXPECT_FP_EQ(0x1.921fb54442d18p-1, func(one));
  }

  void test_ftzdaz(double (*func)(double)) {
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::FTZ |
                                               LIBC_NAMESPACE::testing::DAZ);
    volatile double d = min_denormal;
    EXPECT_FP_EQ(0.0, func(d));
    volatile double one = 1.0;
    EXPECT_FP_EQ(0x1.921fb54442d18p-1, func(one));
  }
#endif // LIBC_TEST_FTZ_DAZ
};

#define LIST_ATAN_TESTS(suffix, func)                                          \
  using LlvmLibcAtanTest##suffix = AtanTest;                                   \
  TEST_F(LlvmLibcAtanTest##suffix, SpecialNumbers) {                           \
    test_special_numbers(&func);                                               \
  }                                                                            \
  static_assert(true, "Require semicolon.")

LIST_ATAN_TESTS(Default, LIBC_NAMESPACE::atan);
LIST_ATAN_TESTS(DoubleEval, atan_double_eval);
LIST_ATAN_TESTS(DoubleEvalFast, atan_double_eval_fast);
LIST_ATAN_TESTS(DoubleEvalSmall, atan_double_eval_small);

#if !defined(LIBC_MATH_HAS_SKIP_ACCURATE_PASS) &&                              \
    !defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY)
TEST_F(LlvmLibcAtanTestDefault, SmallInputs) {
  test_small_inputs_cr(&LIBC_NAMESPACE::atan);
}
TEST_F(LlvmLibcAtanTestDefault, HardToRound) {
  test_hard_to_round(&LIBC_NAMESPACE::atan);
}
#ifdef LIBC_TEST_FTZ_DAZ
TEST_F(LlvmLibcAtanTestDefault, FTZMode) { test_ftz(&LIBC_NAMESPACE::atan); }
TEST_F(LlvmLibcAtanTestDefault, DAZMode) { test_daz(&LIBC_NAMESPACE::atan); }
TEST_F(LlvmLibcAtanTestDefault, FTZDAZMode) {
  test_ftzdaz(&LIBC_NAMESPACE::atan);
}
#endif // LIBC_TEST_FTZ_DAZ
#endif // !LIBC_MATH_HAS_SKIP_ACCURATE_PASS &&
       // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY

#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
TEST_F(LlvmLibcAtanTestDoubleEval, SmallInputs) {
  test_small_inputs_cr(&atan_double_eval);
}
TEST_F(LlvmLibcAtanTestDoubleEval, HardToRound) {
  test_hard_to_round(&atan_double_eval);
}
#ifdef LIBC_TEST_FTZ_DAZ
TEST_F(LlvmLibcAtanTestDoubleEval, FTZMode) { test_ftz(&atan_double_eval); }
TEST_F(LlvmLibcAtanTestDoubleEval, DAZMode) { test_daz(&atan_double_eval); }
TEST_F(LlvmLibcAtanTestDoubleEval, FTZDAZMode) {
  test_ftzdaz(&atan_double_eval);
}
#endif // LIBC_TEST_FTZ_DAZ
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
