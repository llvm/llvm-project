//===-- Unittests for rootnf16 --------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "src/__support/CPP/limits.h"
#include "src/__support/FPUtil/cast.h"
#include "src/math/rootnf16.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"

using LlvmLibcRootnf16Test = LIBC_NAMESPACE::testing::FPTest<float16>;
using LIBC_NAMESPACE::fputil::cast;

static constexpr long long N_MAX =
    LIBC_NAMESPACE::cpp::numeric_limits<long long>::max();
static constexpr long long N_MIN =
    LIBC_NAMESPACE::cpp::numeric_limits<long long>::min();

static constexpr float16 ONE = cast<float16>(1.0);
static constexpr float16 NEG_ONE = cast<float16>(-1.0);
static constexpr float16 TWO = cast<float16>(2.0);
static constexpr float16 NEG_TWO = cast<float16>(-2.0);

TEST_F(LlvmLibcRootnf16Test, NaN) {
  constexpr long long N_VALUES[] = {-3LL, -2LL, 0LL, 1LL, 2LL, 3LL};
  for (long long n : N_VALUES) {
    EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, LIBC_NAMESPACE::rootnf16(aNaN, n), 0);
    EXPECT_MATH_ERRNO(0);

    EXPECT_FP_IS_NAN_WITH_EXCEPTION(LIBC_NAMESPACE::rootnf16(sNaN, n),
                                    FE_INVALID);
    EXPECT_MATH_ERRNO(0);
  }
}

// rootn(x, 0) is a domain error for every x that is not NaN.
TEST_F(LlvmLibcRootnf16Test, ZeroN) {
  const float16 X_VALUES[] = {zero, neg_zero, ONE, NEG_ONE,
                              TWO,  NEG_TWO,  inf, neg_inf};
  for (float16 x : X_VALUES) {
    EXPECT_FP_IS_NAN_WITH_EXCEPTION(LIBC_NAMESPACE::rootnf16(x, 0), FE_INVALID);
    EXPECT_MATH_ERRNO(EDOM);
  }
}

TEST_F(LlvmLibcRootnf16Test, ZeroX) {
  // n > 0: only an odd n keeps the sign of zero.
  constexpr long long POS_ODD[] = {1LL, 3LL, N_MAX};
  for (long long n : POS_ODD) {
    EXPECT_FP_EQ_WITH_EXCEPTION(zero, LIBC_NAMESPACE::rootnf16(zero, n), 0);
    EXPECT_FP_EQ_WITH_EXCEPTION(neg_zero, LIBC_NAMESPACE::rootnf16(neg_zero, n),
                                0);
    EXPECT_MATH_ERRNO(0);
  }
  constexpr long long POS_EVEN[] = {2LL, 4LL, N_MAX - 1};
  for (long long n : POS_EVEN) {
    EXPECT_FP_EQ_WITH_EXCEPTION(zero, LIBC_NAMESPACE::rootnf16(zero, n), 0);
    EXPECT_FP_EQ_WITH_EXCEPTION(zero, LIBC_NAMESPACE::rootnf16(neg_zero, n), 0);
    EXPECT_MATH_ERRNO(0);
  }

  // n < 0: pole error, and only an odd n keeps the sign of zero.
  constexpr long long NEG_ODD[] = {-1LL, -3LL, N_MIN + 1};
  for (long long n : NEG_ODD) {
    EXPECT_FP_EQ_WITH_EXCEPTION(inf, LIBC_NAMESPACE::rootnf16(zero, n),
                                FE_DIVBYZERO);
    EXPECT_MATH_ERRNO(ERANGE);
    EXPECT_FP_EQ_WITH_EXCEPTION(neg_inf, LIBC_NAMESPACE::rootnf16(neg_zero, n),
                                FE_DIVBYZERO);
    EXPECT_MATH_ERRNO(ERANGE);
  }
  constexpr long long NEG_EVEN[] = {-2LL, -4LL, N_MIN};
  for (long long n : NEG_EVEN) {
    EXPECT_FP_EQ_WITH_EXCEPTION(inf, LIBC_NAMESPACE::rootnf16(zero, n),
                                FE_DIVBYZERO);
    EXPECT_MATH_ERRNO(ERANGE);
    EXPECT_FP_EQ_WITH_EXCEPTION(inf, LIBC_NAMESPACE::rootnf16(neg_zero, n),
                                FE_DIVBYZERO);
    EXPECT_MATH_ERRNO(ERANGE);
  }
}

// An even root of a negative number is a domain error.
TEST_F(LlvmLibcRootnf16Test, NegativeXEvenN) {
  const float16 X_VALUES[] = {-min_denormal, NEG_ONE, NEG_TWO, neg_max_normal,
                              neg_inf};
  constexpr long long EVEN[] = {-2LL, 2LL, 4LL, N_MIN, N_MAX - 1};
  for (float16 x : X_VALUES) {
    for (long long n : EVEN) {
      EXPECT_FP_IS_NAN_WITH_EXCEPTION(LIBC_NAMESPACE::rootnf16(x, n),
                                      FE_INVALID);
      EXPECT_MATH_ERRNO(EDOM);
    }
  }
}

TEST_F(LlvmLibcRootnf16Test, Infinity) {
  EXPECT_FP_EQ_WITH_EXCEPTION(inf, LIBC_NAMESPACE::rootnf16(inf, 3), 0);
  EXPECT_FP_EQ_WITH_EXCEPTION(inf, LIBC_NAMESPACE::rootnf16(inf, 2), 0);
  EXPECT_FP_EQ_WITH_EXCEPTION(neg_inf, LIBC_NAMESPACE::rootnf16(neg_inf, 3), 0);

  EXPECT_FP_EQ_WITH_EXCEPTION(zero, LIBC_NAMESPACE::rootnf16(inf, -3), 0);
  EXPECT_FP_EQ_WITH_EXCEPTION(zero, LIBC_NAMESPACE::rootnf16(inf, -2), 0);
  EXPECT_FP_EQ_WITH_EXCEPTION(neg_zero, LIBC_NAMESPACE::rootnf16(neg_inf, -3),
                              0);
  EXPECT_MATH_ERRNO(0);
}

TEST_F(LlvmLibcRootnf16Test, One) {
  constexpr long long N_VALUES[] = {1LL,      -1LL,      2LL,   -2LL,
                                    100000LL, -100000LL, N_MAX, N_MIN};
  for (long long n : N_VALUES)
    EXPECT_FP_EQ_ALL_ROUNDING(ONE, LIBC_NAMESPACE::rootnf16(ONE, n));
  constexpr long long ODD[] = {1LL, -1LL, 3LL, -3LL, N_MAX, N_MIN + 1};
  for (long long n : ODD)
    EXPECT_FP_EQ_ALL_ROUNDING(NEG_ONE, LIBC_NAMESPACE::rootnf16(NEG_ONE, n));
}

// Exact results must not be moved by the rounding mode.
TEST_F(LlvmLibcRootnf16Test, ExactRoots) {
  struct {
    double x;
    long long n;
    double root;
  } constexpr CASES[] = {
      {4.0, 2, 2.0},        {27.0, 3, 3.0},           {-27.0, 3, -3.0},
      {0.25, 2, 0.5},       {1.5625, 2, 1.25},        {243.0, 5, 3.0},
      {-243.0, 5, -3.0},    {729.0, 6, 3.0},          {1024.0, 10, 2.0},
      {32768.0, 15, 2.0},   {0.25, -2, 2.0},          {8.0, -3, 0.5},
      {-0.125, -3, -2.0},   {0x1.0p-24, 24, 0.5},     {0x1.0p-24, -24, 2.0},
      {0x1.0p-24, -8, 8.0}, {0x1.0p-24, 3, 0x1.0p-8},
  };
  for (const auto &c : CASES)
    EXPECT_FP_EQ_ALL_ROUNDING(
        cast<float16>(c.root),
        LIBC_NAMESPACE::rootnf16(cast<float16>(c.x), c.n));

  // rootn(x, 1) = x
  const float16 X_VALUES[] = {min_denormal,
                              -min_denormal,
                              max_denormal,
                              min_normal,
                              max_normal,
                              neg_max_normal,
                              cast<float16>(0x1.554p0)};
  for (float16 x : X_VALUES)
    EXPECT_FP_EQ_ALL_ROUNDING(x, LIBC_NAMESPACE::rootnf16(x, 1));
}

// rootn(x, -1) = 1/x, which is the only case that can overflow.
TEST_F(LlvmLibcRootnf16Test, Overflow) {
  EXPECT_FP_EQ_WITH_EXCEPTION(inf, LIBC_NAMESPACE::rootnf16(min_denormal, -1),
                              FE_OVERFLOW | FE_INEXACT);
  EXPECT_MATH_ERRNO(ERANGE);
  EXPECT_FP_EQ_WITH_EXCEPTION(neg_inf,
                              LIBC_NAMESPACE::rootnf16(-min_denormal, -1),
                              FE_OVERFLOW | FE_INEXACT);
  EXPECT_MATH_ERRNO(ERANGE);

  // Expected values are for: nearest, upward, downward, toward zero.
  EXPECT_FP_EQ_ALL_ROUNDING(inf, inf, max_normal, max_normal,
                            LIBC_NAMESPACE::rootnf16(min_denormal, -1));
  EXPECT_FP_EQ_ALL_ROUNDING(neg_inf, neg_max_normal, neg_inf, neg_max_normal,
                            LIBC_NAMESPACE::rootnf16(-min_denormal, -1));
}

// The result is extremely close to 1, but never equal to it.
TEST_F(LlvmLibcRootnf16Test, HugeN) {
  // Unused when only round-to-nearest is tested, as on baremetal targets.
  [[maybe_unused]] constexpr float16 ABOVE_ONE = cast<float16>(0x1.004p0);
  [[maybe_unused]] constexpr float16 BELOW_ONE = cast<float16>(0x1.ffcp-1);
  constexpr float16 HALF = cast<float16>(0.5);

  // Expected values are for: nearest, upward, downward, toward zero.
  constexpr long long POS[] = {1LL << 20, 1LL << 40, N_MAX - 1, N_MAX};
  for (long long n : POS) {
    EXPECT_FP_EQ_ALL_ROUNDING(ONE, ABOVE_ONE, ONE, ONE,
                              LIBC_NAMESPACE::rootnf16(TWO, n));
    EXPECT_FP_EQ_ALL_ROUNDING(ONE, ONE, BELOW_ONE, BELOW_ONE,
                              LIBC_NAMESPACE::rootnf16(HALF, n));
  }
  constexpr long long NEG[] = {-(1LL << 20), -(1LL << 40), N_MIN + 1, N_MIN};
  for (long long n : NEG) {
    EXPECT_FP_EQ_ALL_ROUNDING(ONE, ONE, BELOW_ONE, BELOW_ONE,
                              LIBC_NAMESPACE::rootnf16(TWO, n));
    EXPECT_FP_EQ_ALL_ROUNDING(ONE, ABOVE_ONE, ONE, ONE,
                              LIBC_NAMESPACE::rootnf16(HALF, n));
  }
  constexpr long long ODD[] = {(1LL << 20) + 1, (1LL << 40) + 1, N_MAX};
  for (long long n : ODD) {
    EXPECT_FP_EQ_ALL_ROUNDING(NEG_ONE, NEG_ONE, -ABOVE_ONE, NEG_ONE,
                              LIBC_NAMESPACE::rootnf16(NEG_TWO, n));
    EXPECT_FP_EQ_ALL_ROUNDING(NEG_ONE, -BELOW_ONE, NEG_ONE, -BELOW_ONE,
                              LIBC_NAMESPACE::rootnf16(NEG_TWO, -n));
  }
}
