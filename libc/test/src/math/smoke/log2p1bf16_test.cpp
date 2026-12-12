//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
/// \file
/// Smoke tests for the log2p1bf16 function.
//
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/bfloat16.h"
#include "src/__support/macros/properties/types.h"
#include "src/math/log2p1bf16.h"
#include "test/UnitTest/FEnvSafeTest.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"

using FPBits = LIBC_NAMESPACE::fputil::FPBits<bfloat16>;

class LlvmLibcLog2p1bf16Test : public LIBC_NAMESPACE::testing::FEnvSafeTest {
  DECLARE_SPECIAL_CONSTANTS(bfloat16)

public:
  void test_special_numbers() {
    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(
        aNaN, LIBC_NAMESPACE::log2p1bf16(aNaN), 0);
    EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(
        aNaN, LIBC_NAMESPACE::log2p1bf16(sNaN), FE_INVALID);
    EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(
        inf, LIBC_NAMESPACE::log2p1bf16(inf), 0);
    EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(
        aNaN, LIBC_NAMESPACE::log2p1bf16(neg_inf), FE_INVALID);
    EXPECT_MATH_ERRNO(EDOM);

    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(
        zero, LIBC_NAMESPACE::log2p1bf16(zero), 0);
    EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(
        neg_zero, LIBC_NAMESPACE::log2p1bf16(neg_zero), 0);
    EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(
        neg_inf, LIBC_NAMESPACE::log2p1bf16(bfloat16(-1.0)), FE_DIVBYZERO);
    EXPECT_MATH_ERRNO(ERANGE);

    const bfloat16 neg_two = FPBits(static_cast<uint16_t>(0xc000U)).get_val();
    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(
        aNaN, LIBC_NAMESPACE::log2p1bf16(neg_two), FE_INVALID);
    EXPECT_MATH_ERRNO(EDOM);

    bfloat16 neg_one_adjacent =
        FPBits(static_cast<uint16_t>(0xbf81U)).get_val();
    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(
        aNaN, LIBC_NAMESPACE::log2p1bf16(neg_one_adjacent), FE_INVALID);
    EXPECT_MATH_ERRNO(EDOM);

    bfloat16 neg_inf_adjacent =
        FPBits(static_cast<uint16_t>(0xff7fU)).get_val();
    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(
        aNaN, LIBC_NAMESPACE::log2p1bf16(neg_inf_adjacent), FE_INVALID);
    EXPECT_MATH_ERRNO(EDOM);

    // log2(1 + x) is exact when 1 + x is a power of two.
    const bfloat16 one = bfloat16(1.0);
    const bfloat16 three = bfloat16(3.0);
    const bfloat16 seven = bfloat16(7.0);
    const bfloat16 neg_one = bfloat16(-1.0);
    const bfloat16 neg_half = bfloat16(-0.5);
    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(
        one, LIBC_NAMESPACE::log2p1bf16(one), 0);
    EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(
        three, LIBC_NAMESPACE::log2p1bf16(seven), 0);
    EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(
        neg_one, LIBC_NAMESPACE::log2p1bf16(neg_half), 0);
    EXPECT_MATH_ERRNO(0);
  }
};

TEST_F(LlvmLibcLog2p1bf16Test, SpecialNumbers) { test_special_numbers(); }
