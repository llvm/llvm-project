//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains smoke tests for exp2f.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "hdr/math_macros.h"
#include "hdr/stdint_proxy.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/rounding_mode.h"
#include "src/__support/math/exp2f_double_eval.h"
#include "src/__support/math/exp2f_float_eval.h"
#include "src/__support/math/exp2f_integer_eval.h"
#include "src/math/exp2f.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"

class Exp2fTest : public LIBC_NAMESPACE::testing::FPTest<float> {
public:
  void test_special_numbers(float (*func)(float),
                            bool check_snan_invalid = false,
                            bool check_errno = true) {
    if (check_snan_invalid) {
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN), FE_INVALID);
    } else {
      EXPECT_FP_EQ(aNaN, func(sNaN));
    }
    if (check_errno)
      EXPECT_MATH_ERRNO(0);

    // A signaling NaN with its sign bit set takes the underflow branch.
    const float neg_sNaN = LIBC_NAMESPACE::testing::opaque(
        FPBits::signaling_nan(Sign::NEG).get_val());
    if (check_snan_invalid) {
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(neg_sNaN), FE_INVALID);
    } else {
      EXPECT_FP_EQ(aNaN, func(neg_sNaN));
    }
    if (check_errno)
      EXPECT_MATH_ERRNO(0);
    EXPECT_TRUE(FPBits(func(sNaN)).is_quiet_nan());
    EXPECT_TRUE(FPBits(func(neg_sNaN)).is_quiet_nan());

    EXPECT_FP_EQ_ALL_ROUNDING(aNaN, func(aNaN));
    if (check_errno)
      EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_ALL_ROUNDING(inf, func(inf));
    if (check_errno)
      EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_ALL_ROUNDING(0.0f, func(neg_inf));
    if (check_errno)
      EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_ALL_ROUNDING(1.0f, func(0.0f));
    if (check_errno)
      EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_ALL_ROUNDING(1.0f, func(-0.0f));
    if (check_errno)
      EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_ALL_ROUNDING(2.0f, func(1.0f));
    EXPECT_FP_EQ_ALL_ROUNDING(0.5f, func(-1.0f));
    EXPECT_FP_EQ_ALL_ROUNDING(4.0f, func(2.0f));
    EXPECT_FP_EQ_ALL_ROUNDING(0.25f, func(-2.0f));
  }

  void test_overflow(float (*func)(float),
                     bool check_exception_and_errno = true) {
    constexpr float VALUES[] = {
        FPBits(0x7f7fffffU).get_val(),
        FPBits(0x43000000U).get_val(),
        FPBits(0x43000001U).get_val(),
    };
    for (float x : VALUES) {
      if (check_exception_and_errno) {
        EXPECT_FP_EQ_WITH_EXCEPTION(inf, func(x), FE_OVERFLOW);
        EXPECT_MATH_ERRNO(ERANGE);
      } else {
        EXPECT_FP_EQ(inf, func(x));
      }
    }
  }

#ifdef LIBC_TEST_FTZ_DAZ
  void test_denormals(float (*func)(float)) {
    EXPECT_FP_EQ(1.0f, func(min_denormal));
    EXPECT_FP_EQ(1.0f, func(max_denormal));
  }
#endif // LIBC_TEST_FTZ_DAZ
};

#ifdef LIBC_TEST_FTZ_DAZ
#define LIST_EXP2F_FTZ_DAZ_TESTS(suffix, func)                                 \
  TEST_F(LlvmLibcExp2fTest##suffix, FTZMode) {                                 \
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::FTZ);  \
    test_denormals(&func);                                                     \
  }                                                                            \
  TEST_F(LlvmLibcExp2fTest##suffix, DAZMode) {                                 \
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::DAZ);  \
    test_denormals(&func);                                                     \
  }                                                                            \
  TEST_F(LlvmLibcExp2fTest##suffix, FTZDAZMode) {                              \
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::FTZ |  \
                                               LIBC_NAMESPACE::testing::DAZ);  \
    test_denormals(&func);                                                     \
  }
#else // !LIBC_TEST_FTZ_DAZ
#define LIST_EXP2F_FTZ_DAZ_TESTS(suffix, func)
#endif // LIBC_TEST_FTZ_DAZ

#define LIST_EXP2F_TESTS(suffix, func, check_snan_invalid,                     \
                         check_exception_and_errno, check_errno)               \
  using LlvmLibcExp2fTest##suffix = Exp2fTest;                                 \
  TEST_F(LlvmLibcExp2fTest##suffix, SpecialNumbers) {                          \
    test_special_numbers(&func, check_snan_invalid, check_errno);              \
  }                                                                            \
  TEST_F(LlvmLibcExp2fTest##suffix, Overflow) {                                \
    test_overflow(&func, check_exception_and_errno);                           \
  }                                                                            \
  LIST_EXP2F_FTZ_DAZ_TESTS(suffix, func)

LIST_EXP2F_TESTS(Default, LIBC_NAMESPACE::exp2f, /*check_snan_invalid=*/true,
                 /*check_exception_and_errno=*/true, /*check_errno=*/true)
LIST_EXP2F_TESTS(DoubleEval, LIBC_NAMESPACE::math::double_eval::exp2f,
                 /*check_snan_invalid=*/false,
                 /*check_exception_and_errno=*/true, /*check_errno=*/true)
LIST_EXP2F_TESTS(FloatEval, LIBC_NAMESPACE::math::float_eval::exp2f,
                 /*check_snan_invalid=*/false,
                 /*check_exception_and_errno=*/true, /*check_errno=*/true)
LIST_EXP2F_TESTS(IntegerEval, LIBC_NAMESPACE::math::integer_eval::exp2f,
                 /*check_snan_invalid=*/false,
                 /*check_exception_and_errno=*/false, /*check_errno=*/false)

static float exp2f_static_rounding(float x) {
  return LIBC_NAMESPACE::math::static_rounding::exp2f(
      x, LIBC_NAMESPACE::fputil::quick_get_round());
}

LIST_EXP2F_TESTS(StaticRounding, exp2f_static_rounding,
                 /*check_snan_invalid=*/false,
                 /*check_exception_and_errno=*/false, /*check_errno=*/false)

#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
TEST(LlvmLibcExp2fTestEvalBits, UpwardStickyBits) {
  using LIBC_NAMESPACE::math::static_rounding::exp2f_eval_bits;
  // For u = U_BITS * 2^-54, the default evaluation gives
  // p = 0x8002'3601'0000'0000. Bit 32 is the only set bit of p below the
  // rounding position.
  constexpr uint64_t U_BITS = 0x0025'708e'a677'd11cULL;
  EXPECT_EQ(uint32_t{0x3fc0'011b},
            exp2f_eval_bits(U_BITS, false, FE_TONEAREST));
  EXPECT_EQ(uint32_t{0x3fc0'011c}, exp2f_eval_bits(U_BITS, false, FE_UPWARD));
  EXPECT_EQ(uint32_t{0x3fc0'011b}, exp2f_eval_bits(U_BITS, false, FE_DOWNWARD));
  EXPECT_EQ(uint32_t{0x3fc0'011b},
            exp2f_eval_bits(U_BITS, false, FE_TOWARDZERO));
}
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
