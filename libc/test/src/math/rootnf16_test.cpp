//===-- Unittests for rootnf16 --------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "src/math/rootnf16.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"
#include "utils/MPFRWrapper/MPFRUtils.h"

using LlvmLibcRootnf16Test = LIBC_NAMESPACE::testing::FPTest<float16>;

namespace mpfr = LIBC_NAMESPACE::testing::mpfr;

// Range: (0, Inf)
static constexpr uint16_t POS_START = 0x0001U;
static constexpr uint16_t POS_STOP = 0x7bffU;

// Range: (-Inf, 0)
static constexpr uint16_t NEG_START = 0x8001U;
static constexpr uint16_t NEG_STOP = 0xfbffU;

// x and n are both passed to MPFR as double, which represents every float16 and
// every n used here exactly. Exact roots are possible for |n| <= 24, and
// results get closer and closer to 1 as |n| grows.
static constexpr long long ALL_N[] = {1,  -1,  2,    -2,    3,     -3,
                                      24, -24, 1001, -1001, 70001, -70001};

TEST_F(LlvmLibcRootnf16Test, PositiveRange) {
  for (long long n : ALL_N)
    for (uint16_t v = POS_START; v <= POS_STOP; ++v) {
      float16 x = FPBits(v).get_val();
      mpfr::BinaryInput<double> input{static_cast<double>(x),
                                      static_cast<double>(n)};
      EXPECT_MPFR_MATCH_ALL_ROUNDING(mpfr::Operation::Rootn, input,
                                     LIBC_NAMESPACE::rootnf16(x, n), 0.5);
    }
}

TEST_F(LlvmLibcRootnf16Test, NegativeRange) {
  for (long long n : ALL_N) {
    // Even roots of negative numbers are NaN, see the smoke test.
    if (n % 2 == 0)
      continue;
    for (uint16_t v = NEG_START; v <= NEG_STOP; ++v) {
      float16 x = FPBits(v).get_val();
      mpfr::BinaryInput<double> input{static_cast<double>(x),
                                      static_cast<double>(n)};
      EXPECT_MPFR_MATCH_ALL_ROUNDING(mpfr::Operation::Rootn, input,
                                     LIBC_NAMESPACE::rootnf16(x, n), 0.5);
    }
  }
}

// x^(1/n) is very close to the midpoint of two consecutive float16 values.
TEST_F(LlvmLibcRootnf16Test, HardToRound) {
  constexpr float16 X = static_cast<float16>(0x1.cf4p-12);
  constexpr long long N = -15824;
  mpfr::BinaryInput<double> input{static_cast<double>(X),
                                  static_cast<double>(N)};
  EXPECT_MPFR_MATCH_ALL_ROUNDING(mpfr::Operation::Rootn, input,
                                 LIBC_NAMESPACE::rootnf16(X, N), 0.5);
}
