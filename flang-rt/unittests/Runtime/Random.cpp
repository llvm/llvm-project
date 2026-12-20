//===-- unittests/Runtime/Random.cpp ----------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "flang/Runtime/random.h"
#include "gtest/gtest.h"
#include "flang-rt/runtime/descriptor.h"
#include "flang-rt/runtime/type-code.h"
#include "flang/Common/float80.h"
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

using namespace Fortran::runtime;

template <int KIND, typename REAL> static void CheckUniformReal() {
  StaticDescriptor<1> statDesc;
  Descriptor &harvest{statDesc.descriptor()};
  static constexpr int n{100000};
  std::vector<REAL> xs(n);
  SubscriptValue extent[1]{n};
  harvest.Establish(TypeCategory::Real, KIND, xs.data(), 1, extent);
  RTNAME(RandomNumber)(harvest, __FILE__, __LINE__);
  // Mean and standard deviation have a 5% tolerance, so double suffices for
  // every kind; the last-bit check below stays in REAL.
  double sum{0};
  int even{0}, odd{0};
  for (REAL x : xs) {
    ASSERT_GE(x, REAL{0});
    ASSERT_LT(x, REAL{1});
    sum += static_cast<double>(x);
    // In [0.5, 1) the spacing of REAL is 2**-digits, so this is the integer
    // formed by all but the leading bit of the significand.
    if (x >= REAL{0.5}) {
      REAL m{std::ldexp(x - REAL{0.5}, std::numeric_limits<REAL>::digits)};
      ++(std::fmod(m, REAL{2}) == 0 ? even : odd);
    }
  }
  double mean{sum / n};
  std::fprintf(
      stderr, "REAL(%d) mean of %d random numbers: %g\n", KIND, n, mean);
  EXPECT_GE(mean, 0.95 * 0.5); // mean of uniform dist [0..1] is of course 0.5
  EXPECT_LE(mean, 1.05 * 0.5);
  double sumsq{0};
  for (REAL x : xs) {
    double diff{static_cast<double>(x) - mean};
    sumsq += diff * diff;
  }
  double sdev{std::sqrt(sumsq / n)};
  std::fprintf(
      stderr, "REAL(%d) stddev of %d random numbers: %g\n", KIND, n, sdev);
  double expect{1.0 / std::sqrt(12.0)}; // stddev of uniform dist [0..1]
  EXPECT_GE(sdev, 0.95 * expect);
  EXPECT_LT(sdev, 1.05 * expect);
  // The last bit of the significand of values in [0.5, 1) must be unbiased.
  std::fprintf(stderr, "REAL(%d) last bit in [0.5, 1): %d even, %d odd\n", KIND,
      even, odd);
  ASSERT_GT(odd, 0);
  double ratio{static_cast<double>(even) / odd};
  EXPECT_GE(ratio, 0.95);
  EXPECT_LE(ratio, 1.05);
}

TEST(RandomNumber, Real4) { CheckUniformReal<4, float>(); }

TEST(RandomNumber, Real8) { CheckUniformReal<8, double>(); }

#if HAS_FLOAT80
TEST(RandomNumber, Real10) {
  unsigned short cw;
  __asm__ volatile("fnstcw %0" : "=m"(cw));
  if (((cw >> 8) & 3) != 3)
    GTEST_SKIP() << "x87 precision control is not 64-bit (e.g. WSL1)";
  CheckUniformReal<10, long double>();
}
#endif

template <int KIND, typename UINT> static void CheckUniformUnsigned() {
  StaticDescriptor<1> statDesc;
  Descriptor &harvest{statDesc.descriptor()};
  static constexpr int n{100000};
  static constexpr int bits{8 * KIND};
  std::vector<UINT> xs(n);
  SubscriptValue extent[1]{n};
  harvest.Establish(TypeCategory::Unsigned, KIND, xs.data(), 1, extent);
  RTNAME(RandomNumber)(harvest, __FILE__, __LINE__);
  // In uniformly distributed values each bit is 1 with probability 1/2, so
  // count, for each bit position, how many values have it set.
  int ones[bits]{};
  for (UINT x : xs) {
    for (int b{0}; b < bits; ++b) {
      ones[b] += (x >> b) & 1;
    }
  }
  for (int b{0}; b < bits; ++b) {
    double fraction{static_cast<double>(ones[b]) / n};
    EXPECT_GE(fraction, 0.95 * 0.5) << "UNSIGNED(" << KIND << ") bit " << b;
    EXPECT_LE(fraction, 1.05 * 0.5) << "UNSIGNED(" << KIND << ") bit " << b;
  }
}

TEST(RandomNumber, Unsigned1) { CheckUniformUnsigned<1, std::uint8_t>(); }

TEST(RandomNumber, Unsigned2) { CheckUniformUnsigned<2, std::uint16_t>(); }

TEST(RandomNumber, Unsigned4) { CheckUniformUnsigned<4, std::uint32_t>(); }

TEST(RandomNumber, Unsigned8) { CheckUniformUnsigned<8, std::uint64_t>(); }

TEST(RandomNumber, RandomSeed) {
  StaticDescriptor<1> statDesc[2];
  Descriptor &desc{statDesc[0].descriptor()};
  std::int32_t n;
  desc.Establish(TypeCategory::Integer, 4, &n, 0, nullptr);
  RTNAME(RandomSeedSize)(&desc, __FILE__, __LINE__);
  EXPECT_EQ(n, 1);
  SubscriptValue extent[1]{1};
  desc.Establish(TypeCategory::Integer, 4, &n, 1, extent);
  RTNAME(RandomSeedGet)(&desc, __FILE__, __LINE__);
  Descriptor &harvest{statDesc[1].descriptor()};
  float x;
  harvest.Establish(TypeCategory::Real, 4, &x, 1, extent);
  RTNAME(RandomNumber)(harvest, __FILE__, __LINE__);
  float got{x};
  RTNAME(RandomSeedPut)(&desc, __FILE__, __LINE__); // n from RandomSeedGet()
  RTNAME(RandomNumber)(harvest, __FILE__, __LINE__);
  EXPECT_EQ(x, got);
}
