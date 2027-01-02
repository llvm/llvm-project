//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the exhaustive tests of the atan2bf16 function.
///
//===----------------------------------------------------------------------===//

#include "exhaustive_test.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/bfloat16.h"
#include "src/math/atan2bf16.h"
#include "test/UnitTest/FPMatcher.h"
#include "utils/MPFRWrapper/MPFRUtils.h"

namespace mpfr = LIBC_NAMESPACE::testing::mpfr;

struct Atan2Bf16Checker : public virtual LIBC_NAMESPACE::testing::Test {
  using FloatType = bfloat16;
  using FPBits = LIBC_NAMESPACE::fputil::FPBits<bfloat16>;
  using StorageType = typename FPBits::StorageType;

  // NOTE: the harness always supplies the first swept range as "x" and the
  // second as "y" (see test_full_range_all_roundings below), but
  // atan2bf16's own signature is atan2bf16(y, x). So the "x" range below
  // feeds atan2bf16's second (x) argument, and "y" feeds its first (y)
  // argument -- PositiveNegativeRange therefore exercises (y < 0, x > 0),
  // and NegativePositiveRange exercises (y > 0, x < 0).
  uint64_t check(uint16_t x_start, uint16_t x_stop, uint16_t y_start,
                 uint16_t y_stop, mpfr::RoundingMode rounding) {
    mpfr::ForceRoundingMode r(rounding);
    if (!r.success)
      return (static_cast<uint64_t>(x_stop) - x_start + 1) *
             (static_cast<uint64_t>(y_stop) - y_start + 1);

    uint64_t failed = 0;
    uint16_t x_bits = x_start;
    do {
      bfloat16 x = FPBits(x_bits).get_val();
      uint16_t y_bits = y_start;
      do {
        bfloat16 y = FPBits(y_bits).get_val();
        mpfr::BinaryInput<bfloat16> input{y, x};
        bfloat16 result = LIBC_NAMESPACE::atan2bf16(y, x);
        if (!TEST_MPFR_MATCH_ROUNDING_SILENTLY(mpfr::Operation::Atan2, input,
                                               result, 0.5, rounding))
          ++failed;
      } while (y_bits++ < y_stop);
    } while (x_bits++ < x_stop);
    return failed;
  }
};

using LlvmLibcAtan2Bf16ExhaustiveTest =
    LlvmLibcExhaustiveMathTest<Atan2Bf16Checker, 1 << 2>;

static constexpr uint16_t POS_START = 0x0000U;
static constexpr uint16_t POS_STOP = 0x7f80U;
static constexpr uint16_t NEG_START = 0x8000U;
static constexpr uint16_t NEG_STOP = 0xff80U;

TEST_F(LlvmLibcAtan2Bf16ExhaustiveTest, PositiveRange) {
  test_full_range_all_roundings(POS_START, POS_STOP, POS_START, POS_STOP);
}

TEST_F(LlvmLibcAtan2Bf16ExhaustiveTest, NegativeRange) {
  test_full_range_all_roundings(NEG_START, NEG_STOP, NEG_START, NEG_STOP);
}

TEST_F(LlvmLibcAtan2Bf16ExhaustiveTest, PositiveNegativeRange) {
  test_full_range_all_roundings(POS_START, POS_STOP, NEG_START, NEG_STOP);
}

TEST_F(LlvmLibcAtan2Bf16ExhaustiveTest, NegativePositiveRange) {
  test_full_range_all_roundings(NEG_START, NEG_STOP, POS_START, POS_STOP);
}
