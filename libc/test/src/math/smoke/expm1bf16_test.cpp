//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for expm1bf16.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/bfloat16.h"
#include "src/__support/FPUtil/cast.h"
#include "src/math/expm1bf16.h"
#include "test/UnitTest/FEnvSafeTest.h"
#include "test/UnitTest/FPMatcher.h"

class LlvmLibcExpm1bf16Test : public LIBC_NAMESPACE::testing::FEnvSafeTest {
  DECLARE_SPECIAL_CONSTANTS(bfloat16)
public:
  void test_special_numbers() {
    EXPECT_FP_IS_NAN(LIBC_NAMESPACE::expm1bf16(aNaN));
    EXPECT_MATH_ERRNO(0);

    EXPECT_FP_IS_NAN_WITH_EXCEPTION(LIBC_NAMESPACE::expm1bf16(sNaN),
                                    FE_INVALID);
    EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_ALL_ROUNDING(inf, LIBC_NAMESPACE::expm1bf16(inf));
    EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_ALL_ROUNDING(LIBC_NAMESPACE::fputil::cast<bfloat16>(-1.0f),
                              LIBC_NAMESPACE::expm1bf16(neg_inf));
    EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_ALL_ROUNDING(zero, LIBC_NAMESPACE::expm1bf16(zero));
    EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_ALL_ROUNDING(neg_zero, LIBC_NAMESPACE::expm1bf16(neg_zero));
    EXPECT_MATH_ERRNO(0);
  }

  void test_overflow() {
    EXPECT_FP_EQ_WITH_EXCEPTION(inf, LIBC_NAMESPACE::expm1bf16(max_normal),
                                FE_OVERFLOW);
    EXPECT_MATH_ERRNO(ERANGE);

    EXPECT_FP_EQ_WITH_EXCEPTION(
        inf,
        LIBC_NAMESPACE::expm1bf16(
            LIBC_NAMESPACE::fputil::cast<bfloat16>(89.0f)),
        FE_OVERFLOW);
    EXPECT_MATH_ERRNO(ERANGE);
  }

  void test_result_near_minus_one() {
    EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_NEAREST(
        LIBC_NAMESPACE::fputil::cast<bfloat16>(-1.0f),
        LIBC_NAMESPACE::expm1bf16(neg_max_normal), FE_INEXACT);
    EXPECT_MATH_ERRNO(0);

    EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_NEAREST(
        LIBC_NAMESPACE::fputil::cast<bfloat16>(-1.0f),
        LIBC_NAMESPACE::expm1bf16(
            LIBC_NAMESPACE::fputil::cast<bfloat16>(-6.25f)),
        FE_INEXACT);
    EXPECT_MATH_ERRNO(0);

    // expm1(x) is in (-1, -1 + 2^-8) for x <= -6.25, so the directed rounding
    // modes must not return -1 for RU and RZ.
    bfloat16 x = LIBC_NAMESPACE::fputil::cast<bfloat16>(-6.25f);
    bfloat16 minus_one = LIBC_NAMESPACE::fputil::cast<bfloat16>(-1.0f);
    bfloat16 above_minus_one = bits(0xbf7fU); // -1 + 2^-8
    EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_UPWARD(
        above_minus_one, LIBC_NAMESPACE::expm1bf16(x), FE_INEXACT);
    EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_DOWNWARD(
        minus_one, LIBC_NAMESPACE::expm1bf16(x), FE_INEXACT);
    EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_TOWARD_ZERO(
        above_minus_one, LIBC_NAMESPACE::expm1bf16(x), FE_INEXACT);
  }

  void check_overflow_all_rounding_modes(bfloat16 x) {
    EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_NEAREST(
        inf, LIBC_NAMESPACE::expm1bf16(x), FE_OVERFLOW);
    EXPECT_MATH_ERRNO(ERANGE);
    EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_UPWARD(
        inf, LIBC_NAMESPACE::expm1bf16(x), FE_OVERFLOW);
    EXPECT_MATH_ERRNO(ERANGE);
    EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_DOWNWARD(
        max_normal, LIBC_NAMESPACE::expm1bf16(x), FE_OVERFLOW);
    EXPECT_MATH_ERRNO(ERANGE);
    EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_TOWARD_ZERO(
        max_normal, LIBC_NAMESPACE::expm1bf16(x), FE_OVERFLOW);
    EXPECT_MATH_ERRNO(ERANGE);
  }

  void test_overflow_all_rounding_modes() {
    check_overflow_all_rounding_modes(max_normal);
    check_overflow_all_rounding_modes(
        LIBC_NAMESPACE::fputil::cast<bfloat16>(89.0f));
  }

  // For tiny x, expm1(x) = x + x^2 / 2 + ..., which is just above x.
  void test_tiny_inputs() {
    bfloat16 x = min_denormal;
    EXPECT_FP_EQ_ALL_ROUNDING(x, bits(0x0002U), x, x,
                              LIBC_NAMESPACE::expm1bf16(x));
  }

  // Inputs that are handled by the exceptional-value table, with MPFR results.
  void test_exceptional_values() {
#ifndef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
    // Expected results are listed as (RN, RU, RD, RZ).
    EXPECT_FP_EQ_ALL_ROUNDING(bits(0x3EE8U), bits(0x3EE8U), bits(0x3EE7U),
                              bits(0x3EE7U),
                              LIBC_NAMESPACE::expm1bf16(bits(0x3EBFU)));
    EXPECT_FP_EQ_ALL_ROUNDING(bits(0x4D9FU), bits(0x4DA0U), bits(0x4D9FU),
                              bits(0x4D9FU),
                              LIBC_NAMESPACE::expm1bf16(bits(0x419DU)));
    EXPECT_FP_EQ_ALL_ROUNDING(bits(0x55F0U), bits(0x55F0U), bits(0x55EFU),
                              bits(0x55EFU),
                              LIBC_NAMESPACE::expm1bf16(bits(0x41F9U)));
    EXPECT_FP_EQ_ALL_ROUNDING(bits(0xBE4EU), bits(0xBE4DU), bits(0xBE4EU),
                              bits(0xBE4DU),
                              LIBC_NAMESPACE::expm1bf16(bits(0xBE66U)));
#endif // !LIBC_MATH_HAS_SKIP_ACCURATE_PASS
  }

  // expm1(1) = 1.71828... and expm1(-1) = -0.63212...
  void test_common_values() {
    EXPECT_FP_EQ_ALL_ROUNDING(
        bits(0x3FDCU), bits(0x3FDCU), bits(0x3FDBU), bits(0x3FDBU),
        LIBC_NAMESPACE::expm1bf16(
            LIBC_NAMESPACE::fputil::cast<bfloat16>(1.0f)));
    EXPECT_FP_EQ_ALL_ROUNDING(
        bits(0xBF22U), bits(0xBF21U), bits(0xBF22U), bits(0xBF21U),
        LIBC_NAMESPACE::expm1bf16(
            LIBC_NAMESPACE::fputil::cast<bfloat16>(-1.0f)));
  }

private:
  static bfloat16 bits(uint16_t u) {
    return LIBC_NAMESPACE::fputil::FPBits<bfloat16>(u).get_val();
  }
};

TEST_F(LlvmLibcExpm1bf16Test, SpecialNumbers) { test_special_numbers(); }
TEST_F(LlvmLibcExpm1bf16Test, Overflow) { test_overflow(); }
TEST_F(LlvmLibcExpm1bf16Test, ResultNearMinusOne) {
  test_result_near_minus_one();
}
TEST_F(LlvmLibcExpm1bf16Test, OverflowAllRoundingModes) {
  test_overflow_all_rounding_modes();
}
TEST_F(LlvmLibcExpm1bf16Test, TinyInputs) { test_tiny_inputs(); }
TEST_F(LlvmLibcExpm1bf16Test, ExceptionalValues) { test_exceptional_values(); }
TEST_F(LlvmLibcExpm1bf16Test, CommonValues) { test_common_values(); }
