//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Smoke test for pownbf16
///
/// Verifies special number and edge cases (aNAN, sNAN, divide by zero,
/// positive/negative infinity, zero), over/under flow, subnormal inputs
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "src/__support/CPP/limits.h"
#include "src/__support/FPUtil/bfloat16.h"
#include "src/math/pownbf16.h"
#include "test/UnitTest/FEnvSafeTest.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"

class LlvmLibcPownBf16Test : public LIBC_NAMESPACE::testing::FEnvSafeTest {
  DECLARE_SPECIAL_CONSTANTS(bfloat16)

public:
  void test_special_numbers() {
    constexpr int NEG_ODD = -7;
    constexpr int NEG_EVEN = -6;
    constexpr int POS_ODD = 7;
    constexpr int POS_EVEN = 6;

    EXPECT_FP_EQ_ALL_ROUNDING(bfloat16(1.0f),
                              LIBC_NAMESPACE::pownbf16(aNaN, 0));
    EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_ALL_ROUNDING(bfloat16(1.0f),
                              LIBC_NAMESPACE::pownbf16(sNaN, 0));
    EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_ALL_ROUNDING(aNaN, LIBC_NAMESPACE::pownbf16(aNaN, 1));
    EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(
        aNaN, LIBC_NAMESPACE::pownbf16(sNaN, 1), FE_INVALID);
    EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_ALL_ROUNDING(bfloat16(1.0f),
                              LIBC_NAMESPACE::pownbf16(zero, 0));

    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(
        inf, LIBC_NAMESPACE::pownbf16(zero, NEG_ODD), FE_DIVBYZERO);
    EXPECT_MATH_ERRNO(ERANGE);

    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(
        inf, LIBC_NAMESPACE::pownbf16(zero, NEG_EVEN), FE_DIVBYZERO);
    EXPECT_MATH_ERRNO(ERANGE);

    EXPECT_FP_EQ_ALL_ROUNDING(zero, LIBC_NAMESPACE::pownbf16(zero, POS_ODD));

    EXPECT_FP_EQ_ALL_ROUNDING(zero, LIBC_NAMESPACE::pownbf16(zero, POS_EVEN));

    EXPECT_FP_EQ_ALL_ROUNDING(bfloat16(1.0f),
                              LIBC_NAMESPACE::pownbf16(neg_zero, 0));

    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(
        neg_inf, LIBC_NAMESPACE::pownbf16(neg_zero, NEG_ODD), FE_DIVBYZERO);
    EXPECT_MATH_ERRNO(ERANGE);

    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(
        inf, LIBC_NAMESPACE::pownbf16(neg_zero, NEG_EVEN), FE_DIVBYZERO);
    EXPECT_MATH_ERRNO(ERANGE);

    EXPECT_FP_EQ_ALL_ROUNDING(neg_zero,
                              LIBC_NAMESPACE::pownbf16(neg_zero, POS_ODD));

    EXPECT_FP_EQ_ALL_ROUNDING(zero,
                              LIBC_NAMESPACE::pownbf16(neg_zero, POS_EVEN));

    EXPECT_FP_EQ_ALL_ROUNDING(bfloat16(1.0f),
                              LIBC_NAMESPACE::pownbf16(bfloat16(1.0), 0));

    EXPECT_FP_EQ_ALL_ROUNDING(bfloat16(1.0f),
                              LIBC_NAMESPACE::pownbf16(bfloat16(1.0), INT_MAX));

    EXPECT_FP_EQ_ALL_ROUNDING(bfloat16(1.0f),
                              LIBC_NAMESPACE::pownbf16(bfloat16(1.0), INT_MIN));

    EXPECT_FP_EQ_ALL_ROUNDING(
        -bfloat16(1.0f), LIBC_NAMESPACE::pownbf16(bfloat16(-1.0), POS_ODD));

    EXPECT_FP_EQ_ALL_ROUNDING(
        bfloat16(1.0f), LIBC_NAMESPACE::pownbf16(bfloat16(-1.0), POS_EVEN));

    EXPECT_FP_EQ_ALL_ROUNDING(
        -bfloat16(1.0f), LIBC_NAMESPACE::pownbf16(bfloat16(-1.0), NEG_ODD));

    EXPECT_FP_EQ_ALL_ROUNDING(
        bfloat16(1.0f), LIBC_NAMESPACE::pownbf16(bfloat16(-1.0), NEG_EVEN));

    EXPECT_FP_EQ_ALL_ROUNDING(inf, LIBC_NAMESPACE::pownbf16(inf, POS_ODD));

    EXPECT_FP_EQ_ALL_ROUNDING(zero, LIBC_NAMESPACE::pownbf16(inf, NEG_ODD));

    EXPECT_FP_EQ_ALL_ROUNDING(neg_inf,
                              LIBC_NAMESPACE::pownbf16(neg_inf, POS_ODD));

    EXPECT_FP_EQ_ALL_ROUNDING(inf, LIBC_NAMESPACE::pownbf16(neg_inf, POS_EVEN));

    EXPECT_FP_EQ_ALL_ROUNDING(neg_zero,
                              LIBC_NAMESPACE::pownbf16(neg_inf, NEG_ODD));

    EXPECT_FP_EQ_ALL_ROUNDING(zero,
                              LIBC_NAMESPACE::pownbf16(neg_inf, NEG_EVEN));
  }

  void test_integer_exponents() {
    EXPECT_FP_EQ_ALL_ROUNDING(bfloat16(1.0f),
                              LIBC_NAMESPACE::pownbf16(bfloat16(2.0f), 0));

    EXPECT_FP_EQ_ALL_ROUNDING(bfloat16(2.0f),
                              LIBC_NAMESPACE::pownbf16(bfloat16(2.0f), 1));

    EXPECT_FP_EQ_ALL_ROUNDING(bfloat16(4.0f),
                              LIBC_NAMESPACE::pownbf16(bfloat16(2.0f), 2));

    EXPECT_FP_EQ_ALL_ROUNDING(bfloat16(8.0f),
                              LIBC_NAMESPACE::pownbf16(bfloat16(2.0f), 3));

    EXPECT_FP_EQ_ALL_ROUNDING(bfloat16(16.0f),
                              LIBC_NAMESPACE::pownbf16(bfloat16(2.0f), 4));

    EXPECT_FP_EQ_ALL_ROUNDING(bfloat16(256.0f),
                              LIBC_NAMESPACE::pownbf16(bfloat16(2.0f), 8));

    EXPECT_FP_EQ_ALL_ROUNDING(bfloat16(0.00390625f),
                              LIBC_NAMESPACE::pownbf16(bfloat16(2.0f), -8));

    EXPECT_FP_EQ_ALL_ROUNDING(bfloat16(0.5f),
                              LIBC_NAMESPACE::pownbf16(bfloat16(2.0f), -1));

    EXPECT_FP_EQ_ALL_ROUNDING(bfloat16(0.25f),
                              LIBC_NAMESPACE::pownbf16(bfloat16(2.0f), -2));

    EXPECT_FP_EQ_ALL_ROUNDING(bfloat16(-8.0f),
                              LIBC_NAMESPACE::pownbf16(bfloat16(-2.0f), 3));

    EXPECT_FP_EQ_ALL_ROUNDING(bfloat16(16.0f),
                              LIBC_NAMESPACE::pownbf16(bfloat16(-2.0f), 4));

    EXPECT_FP_EQ_ALL_ROUNDING(bfloat16(-0.5f),
                              LIBC_NAMESPACE::pownbf16(bfloat16(-2.0f), -1));

    EXPECT_FP_EQ_ALL_ROUNDING(bfloat16(0.25f),
                              LIBC_NAMESPACE::pownbf16(bfloat16(-2.0f), -2));
  }

  void test_overflow_underflow() {
    // Overflow: 2^128 ≈ 3.40282367e38 > max finite bfloat16
    // (0x7F7F ≈ 3.38953139e38).
    EXPECT_FP_EQ_WITH_EXCEPTION(inf,
                                LIBC_NAMESPACE::pownbf16(bfloat16(2.0f), 128),
                                FE_OVERFLOW | FE_INEXACT);
    EXPECT_MATH_ERRNO(ERANGE);

    // Underflow: 2^-134 ≈ 4.59177481e-41 = 0.5 * min positive
    // subnormal bfloat16 (0x0001 = 2^-133).
    EXPECT_FP_EQ_WITH_EXCEPTION(zero,
                                LIBC_NAMESPACE::pownbf16(bfloat16(2.0f), -134),
                                FE_UNDERFLOW | FE_INEXACT);
    EXPECT_MATH_ERRNO(ERANGE);
  }

  void test_subnormal_inputs() {
    const bfloat16 min_subnormal = bfloat16(0x1p-133f);
    const bfloat16 max_subnormal = bfloat16(127.0f * 0x1p-133f);

    EXPECT_FP_EQ_WITH_EXCEPTION(zero,
                                LIBC_NAMESPACE::pownbf16(min_subnormal, 8),
                                FE_UNDERFLOW | FE_INEXACT);

    EXPECT_FP_EQ_WITH_EXCEPTION(inf,
                                LIBC_NAMESPACE::pownbf16(min_subnormal, -1),
                                FE_OVERFLOW | FE_INEXACT);

    // Reciprocal of the largest subnormal rounds to 0x7E81 in round-to-nearest.
    EXPECT_FP_EQ(bfloat16(0x1.02p126f),
                 LIBC_NAMESPACE::pownbf16(max_subnormal, -1));
  }
};

TEST_F(LlvmLibcPownBf16Test, SpecialNumbers) { test_special_numbers(); }

TEST_F(LlvmLibcPownBf16Test, IntegerPowers) { test_integer_exponents(); }

TEST_F(LlvmLibcPownBf16Test, OverflowUnderflow) { test_overflow_underflow(); }

TEST_F(LlvmLibcPownBf16Test, SubnormalInputs) { test_subnormal_inputs(); }
