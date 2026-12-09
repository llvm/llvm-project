//===-- Exhaustive test for pownbf16 --------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "exhaustive_test.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/bfloat16.h"
#include "src/math/pownbf16.h"
#include "test/UnitTest/FPMatcher.h"
#include "utils/MPFRWrapper/MPFRUtils.h"

namespace mpfr = LIBC_NAMESPACE::testing::mpfr;

struct Pownbf16Checker : public virtual LIBC_NAMESPACE::testing::Test {
  using FloatType = bfloat16;
  using FPBits = LIBC_NAMESPACE::fputil::FPBits<bfloat16>;
  using StorageType = typename FPBits::StorageType;

  uint64_t check(uint16_t start, uint16_t stop, mpfr::RoundingMode rounding) {
    mpfr::ForceRoundingMode r(rounding);
    if (!r.success)
      return true;

    constexpr intmax_t EXPONENTS[] = {
        -20000, -1000, -270, -135, -128, -100, -10, -7,   -5,
        -4,     -3,    -2,   -1,   0,    1,    2,   3,    4,
        5,      7,     10,   100,  128,  135,  270, 1000, 20000};

    uint16_t bits = start;
    uint64_t failed = 0;
    do {
      bfloat16 x = FPBits(bits).get_val();
      for (intmax_t n : EXPONENTS) {
        // Adjust input struct & Operation::Pown to match MPFRUtils.h
        mpfr::BinaryInput<bfloat16, intmax_t> input{x, n};
        bool correct = TEST_MPFR_MATCH_ROUNDING_SILENTLY(
            mpfr::Operation::Pown, input, LIBC_NAMESPACE::pownbf16(x, n), 0.5,
            rounding);
        failed += (!correct);
      }
    } while (bits++ < stop);
    return failed;
  }
};

using LlvmLibcPownbf16ExhaustiveTest =
    LlvmLibcExhaustiveMathTest<Pownbf16Checker, 1 << 8>;

// Range: [0, inf]
static constexpr uint16_t POS_START = 0x0000U;
static constexpr uint16_t POS_STOP = 0x7F80U;

TEST_F(LlvmLibcPownbf16ExhaustiveTest, PositiveRange) {
  test_full_range_all_roundings(POS_START, POS_STOP);
}

// Range: [-0, -inf]
static constexpr uint16_t NEG_START = 0x8000U;
static constexpr uint16_t NEG_STOP = 0xFF80U;

TEST_F(LlvmLibcPownbf16ExhaustiveTest, NegativeRange) {
  test_full_range_all_roundings(NEG_START, NEG_STOP);
}
