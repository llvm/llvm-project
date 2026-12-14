//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// UNSUPPORTED: c++03, c++11, c++14
// <numeric>

// template<class _M, class _N>
// constexpr common_type_t<_M,_N> lcm(_M __m, _N __n)

#include <numeric>
#include <cassert>
#include <climits>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "test_macros.h"
#include "type_algorithms.h"

constexpr struct {
  int x;
  int y;
  int expect;
} Cases[] = {
    {0, 0, 0},
    {1, 0, 0},
    {0, 1, 0},
    {1, 1, 1},
    {2, 3, 6},
    {2, 4, 4},
    {3, 17, 51},
    {36, 18, 36}
};

template <typename Input1, typename Input2, typename Output>
constexpr bool test0(int in1, int in2, int out)
{
    auto value1 = static_cast<Input1>(in1);
    auto value2 = static_cast<Input2>(in2);
    static_assert(std::is_same_v<Output, decltype(std::lcm(value1, value2))>, "");
    static_assert(std::is_same_v<Output, decltype(std::lcm(value2, value1))>, "");
    assert(static_cast<Output>(out) == std::lcm(value1, value2));
    return true;
}

template <typename T, typename U>
constexpr bool do_test(int = 0) {
  using Output    = std::common_type_t<T, U>;
  bool accumulate = true;
  for (auto TC : Cases) {
    if constexpr (std::is_signed_v<T> && std::is_signed_v<U>) {
      accumulate &= test0<T, U, Output>(TC.x, TC.y, TC.expect);
      accumulate &= test0<T, U, Output>(-TC.x, TC.y, TC.expect);
      accumulate &= test0<T, U, Output>(TC.x, -TC.y, TC.expect);
      accumulate &= test0<T, U, Output>(-TC.x, -TC.y, TC.expect);
    } else if constexpr (std::is_unsigned_v<T> && std::is_unsigned_v<U>) {
      accumulate &= test0<T, U, Output>(TC.x, TC.y, TC.expect);
    } else if constexpr (std::is_signed_v<T> && std::is_unsigned_v<U>) {
      accumulate &= test0<T, U, Output>(TC.x, TC.y, TC.expect);
      accumulate &= test0<T, U, Output>(-TC.x, TC.y, TC.expect);
    } else if constexpr (std::is_unsigned_v<T> && std::is_signed_v<U>) {
      accumulate &= test0<T, U, Output>(TC.x, TC.y, TC.expect);
      accumulate &= test0<T, U, Output>(TC.x, -TC.y, TC.expect);
    }
  }
  return accumulate;
}

template <class T>
constexpr bool test_limits() {
    assert(std::lcm(std::numeric_limits<T>::max() - 1, std::numeric_limits<T>::max() - 1) == std::numeric_limits<T>::max() - 1);
    assert(std::lcm(std::numeric_limits<T>::max(), std::numeric_limits<T>::max()) == std::numeric_limits<T>::max());
    return true;
}

int non_cce; // a value that can't possibly be constexpr

struct DoTest {
  template <typename T, typename U>
  constexpr void operator()() {
    static_assert(do_test<T, U>(), "");
    assert((do_test<T, U>(non_cce)));
  }
};

int main(int, char**) {
  types::for_each_in_cartesian_product(types::integer_types(), types::integer_types(), DoTest());

  //  LWG#2837
  {
    auto res1 = std::lcm(static_cast<std::int64_t>(1234), INT32_MIN);
    TEST_IGNORE_NODISCARD std::lcm(INT_MIN, 2UL);   // this used to trigger UBSAN
    static_assert(std::is_same_v<decltype(res1), std::int64_t>, "");
    assert(res1 == 1324997410816LL);
  }

    // https://llvm.org/PR96196
    {
        assert(test_limits<unsigned int>());
        assert(test_limits<std::uint32_t>());
        assert(test_limits<std::uint64_t>());
        assert(test_limits<int>());
        assert(test_limits<std::int32_t>());
        assert(test_limits<std::int64_t>());

        static_assert(test_limits<unsigned int>(), "");
        static_assert(test_limits<std::uint32_t>(), "");
        static_assert(test_limits<std::uint64_t>(), "");
        static_assert(test_limits<int>(), "");
        static_assert(test_limits<std::int32_t>(), "");
        static_assert(test_limits<std::int64_t>(), "");
    }

    return 0;
}
