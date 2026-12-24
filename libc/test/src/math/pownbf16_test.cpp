//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Exhaustive test for pownbf16
///
//===----------------------------------------------------------------------===//

#include "hdr/stdint_proxy.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/bfloat16.h"
#include "src/math/pownbf16.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"
#include "utils/MPFRWrapper/MPFRUtils.h"

namespace mpfr = LIBC_NAMESPACE::testing::mpfr;

using LlvmLibcPownbf16Test = LIBC_NAMESPACE::testing::FPTest<bfloat16>;

TEST_F(LlvmLibcPownbf16Test, AllInputs) {
  constexpr long long int EXPONENTS[] = {
      LLONG_MIN, -20000, -1000, -270, -135, -128, -100, -10,   -7,       -5,
      -4,        -3,     -2,    -1,   0,    1,    2,    3,     4,        5,
      7,         10,     100,   128,  135,  270,  1000, 20000, LLONG_MAX};

  for (uint32_t bits = 0; bits <= 0xFFFFU; ++bits) {
    FPBits xbits(static_cast<uint16_t>(bits));
    // GNU MPFR does not distinguish signaling NaNs from quiet NaNs and treats
    // mpfr_pow(NaN, 0) as 1.0, whereas IEEE 754-2019 requires pown(sNaN, 0) to
    // return qNaN and raise FE_INVALID. Test signaling NaNs separately below.
    if (xbits.is_signaling_nan())
      continue;

    bfloat16 x = xbits.get_val();
    for (long long int n : EXPONENTS) {
      mpfr::BinaryInputFloatInt<bfloat16, long long int> input{x, n};
      ASSERT_MPFR_MATCH_ALL_ROUNDING(mpfr::Operation::Pown, input,
                                     LIBC_NAMESPACE::pownbf16(x, n), 0.5);
    }
  }
}

// Verify IEEE 754-2019 Section 9.2.1 behavior for NaNs:
// pown(qNaN, 0) = 1 without exceptions, while pown(sNaN, n) always returns
// qNaN and raises FE_INVALID (including when n = 0).
TEST_F(LlvmLibcPownbf16Test, SpecialNumbers) {
  EXPECT_FP_EQ_ALL_ROUNDING(bfloat16(1.0f), LIBC_NAMESPACE::pownbf16(aNaN, 0));
  EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(
      aNaN, LIBC_NAMESPACE::pownbf16(sNaN, 0), FE_INVALID);
  EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(
      aNaN, LIBC_NAMESPACE::pownbf16(sNaN, 1), FE_INVALID);
  EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(
      aNaN, LIBC_NAMESPACE::pownbf16(sNaN, -2), FE_INVALID);
}