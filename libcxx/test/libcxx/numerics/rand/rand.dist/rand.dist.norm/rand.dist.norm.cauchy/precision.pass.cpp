//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: c++03

#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>

namespace aq_strategy {
  // When long double has 65 to 128 bits of precision, libc++'s current
  // implementation of generate_canonical calls our 64-bit generator twice.
  // Adjust the generator's output accordingly.
  constexpr bool should_invoke_twice_per_gen =
    std::numeric_limits<long double>::digits > 64;
  constexpr int count = should_invoke_twice_per_gen ? 2 : 1;

  // This test does not handle more than 128 bits of precision in long double.
  // No common platform exceeds this limit.
  static_assert(std::numeric_limits<long double>::digits <= 128, "");
}

// AlwaysQuarter is a mock generator for white-box testing.
// We want each invocation of uniform_real_distribution<long double>
// on [0, 1) with this generator to produce exactly 1/4.
//
// In the current implementation, if only one invocation of the generator
// is needed, returning 2^62 (one quarter of the number of distinct values
// representable by uint64_t) suffices.
//
// If two invocations are needed, since generate_canonical generates the
// least significant bits first, we return 0 on the first invocation
// and 2^62 on the second, then repeat.
//
// Note that this generator does not fully satisfy the requirements of
// a uniform random bit generator. It is used here solely as a mock for
// white-box testing.
class AlwaysQuarter {
  int remaining_ = aq_strategy::count;

public:
  using result_type = std::uint64_t;

  static constexpr result_type min() { return 0; }
  static constexpr result_type max() { return UINT64_MAX; }

  result_type operator()() {
    if (--remaining_ != 0)
      return 0;

    remaining_ = aq_strategy::count;
    return result_type{1} << 62;
  }
};

int main(int, char**) {
  AlwaysQuarter g;

  // If this assertion fails, the implementation of generate_canonical may
  // have changed. Check whether the mock needs updating before interpreting
  // the result of the precision test below.
  assert(std::uniform_real_distribution<long double>{}(g) == 0.25L);

  const auto x = std::cauchy_distribution<long double>{}(g);
  constexpr auto eps = std::numeric_limits<long double>::epsilon();

  // Let p denote the approximation of pi used in the computation.
  // The current implementation gives X = tan(p * U), where U is
  // always 1/4 by construction. In exact arithmetic, we would have
  // tan(pi / 4) = 1.
  //
  // By Taylor expansion,
  //   tan(p / 4) - 1 = (p - pi) / 2 + O((p - pi)^2).
  // With the original double-precision literal, this error is
  // approximately -6.12e-17, or about -565 eps for a long double
  // with 64 bits of precision.
  //
  // With pi correctly rounded to long double, |p - pi| is at most
  // eps, so the resulting error is at most eps / 2 to first order.
  // To allow for additional rounding errors, particularly in tan,
  // we relax the tolerance to 16 eps, still well below the original
  // error on platforms with 64 bits of precision.
  assert(std::abs(x - 1) < 16 * eps);
}
