//===-- Unittests for nearest_integer -------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/nearest_integer.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/RoundingModeUtils.h"
#include "test/UnitTest/Test.h"

namespace {

using LIBC_NAMESPACE::fputil::testing::ForceRoundingMode;
using LIBC_NAMESPACE::fputil::testing::RoundingMode;

// The result is an integer r with |x - r| <= 0.5 in all rounding modes.  For
// the inputs below, exactly one integer satisfies that.
template <typename T> struct Case {
  T input;
  T expected;
};

template <typename T> void test_all_rounding_modes() {
  using FPBits = LIBC_NAMESPACE::fputil::FPBits<T>;
  // The largest value that is less than 0.5.  The generic implementation
  // returned 1 for it when rounding upward, and -1 for its negation when
  // rounding downward.
  const T below_half = FPBits(static_cast<typename FPBits::StorageType>(
                                  FPBits(T(0.5)).uintval() - 1))
                           .get_val();
  const Case<T> cases[] = {
      {below_half, T(0.0)}, {-below_half, T(-0.0)}, {T(0.25), T(0.0)},
      {T(-0.25), T(-0.0)},  {T(0.75), T(1.0)},      {T(-0.75), T(-1.0)},
      {T(1.25), T(1.0)},    {T(-1.25), T(-1.0)},    {T(1.75), T(2.0)},
      {T(-1.75), T(-2.0)},  {T(2.0), T(2.0)},       {T(-2.0), T(-2.0)},
      {T(1.0e6), T(1.0e6)}, {T(-1.0e6), T(-1.0e6)},
  };
  // With LIBC_MATH_ASSUME_ROUND_NEAREST_ONLY, only round-to-nearest is tested.
  constexpr RoundingMode MODES[] = {
      RoundingMode::Nearest,
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
      RoundingMode::Upward,
      RoundingMode::Downward,
      RoundingMode::TowardZero,
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  };
  for (RoundingMode mode : MODES) {
    ForceRoundingMode r(mode);
    if (!r.success)
      continue;
    for (const Case<T> &c : cases) {
      // volatile prevents constant folding with a default rounding mode.
      volatile T x = c.input;
      // The sign of a zero result depends on the rounding mode.
      EXPECT_TRUE(LIBC_NAMESPACE::fputil::generic::nearest_integer(x) ==
                  c.expected);
      EXPECT_TRUE(LIBC_NAMESPACE::fputil::nearest_integer(x) == c.expected);
    }
  }
}

} // anonymous namespace

TEST(LlvmLibcNearestIntegerTest, FloatAllRoundingModes) {
  test_all_rounding_modes<float>();
}

TEST(LlvmLibcNearestIntegerTest, DoubleAllRoundingModes) {
  test_all_rounding_modes<double>();
}
