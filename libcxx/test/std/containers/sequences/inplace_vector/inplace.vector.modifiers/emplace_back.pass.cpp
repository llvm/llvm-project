//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++26
// UNSUPPORTED: libcpp-has-no-experimental-inplace-vector

// <inplace_vector>

// template<class... Args>
//   constexpr reference emplace_back(Args&&... args);

#include <cassert>
#include <concepts>
#include <inplace_vector>
#include <ranges>
#include <string>
#include <utility>

#include "../common.h"
#include "MoveOnly.h"
#include "test_macros.h"

struct A {
  int i;
  int j;

  constexpr A() = default;
  constexpr explicit A(int ii, int jj) : i(ii), j(jj) {}
  constexpr bool operator==(const A& other) const = default;
};

struct DefaultValue {
  int value = 42;
};

template <typename T>
constexpr bool test() {
  for (int size = 0; size < 5; ++size) {
    std::inplace_vector<T, 5> c(std::from_range, std::views::iota(0, size));
    std::same_as<T&> decltype(auto) r = c.emplace_back(100);
    assert(&r == &c.back());

    assert(std::cmp_equal(c.size(), size + 1));
    assert(std::ranges::equal(std::ranges::subrange(c.begin(), c.begin() + size), std::views::iota(0, size)));
    assert(c[size] == 100);
  }

  {
    std::inplace_vector<A, 1> c{};
    std::same_as<A&> decltype(auto) r = c.emplace_back(2, 4);
    assert(c.size() == 1);
    assert(&r == &c.back());
    assert(c[0] == A(2, 4));
  }

  { // the argument may refer to an element of the container itself
    std::inplace_vector<T, 4> c{1, 2, 3};
    c.emplace_back(c[0]);
    assert_inplace_vector_equal(c, {1, 2, 3, 1});
  }

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    {
      std::inplace_vector<DefaultValue, 2> c;
      DefaultValue& r = c.emplace_back();
      assert(&r == &c.back());
      assert(r.value == 42);
    }

    {
      std::inplace_vector<std::string, 3> c;
      c.emplace_back(3, 'a');
      c.emplace_back("bb");
      c.emplace_back(c[0]);
      assert_inplace_vector_equal(c, {"aaa", "bb", "aaa"});
    }

    {
      std::inplace_vector<MoveOnly, 2> c;
      c.emplace_back(1);
      c.emplace_back(MoveOnly(2));
      assert(c[0].get() == 1 && c[1].get() == 2);
    }
  }

  { // N == 1
    std::inplace_vector<T, 1> c;
    std::same_as<T&> decltype(auto) r = c.emplace_back(1);
    assert(&r == &c.back());
    assert_inplace_vector_equal(c, {1});
  }

  return true;
}

#ifndef TEST_HAS_NO_EXCEPTIONS
void test_exceptions() {
  { // N == 1
    std::inplace_vector<int, 1> c{1};
    assert_throws_bad_alloc([&] { c.emplace_back(2); });
    assert_inplace_vector_equal(c, {1});
  }

  {
    std::inplace_vector<int, 5> c{0, 1, 2, 3, 4};
    assert_throws_bad_alloc([&] { c.emplace_back(100); });
    assert_inplace_vector_equal(c, {0, 1, 2, 3, 4});
  }

  {
    std::inplace_vector<int, 0> c;
    assert_throws_bad_alloc([&] { c.emplace_back(100); });
    assert(c.empty());
  }

  {
    std::inplace_vector<ThrowingValue, 5> c{ThrowingValue(0), ThrowingValue(1), ThrowingValue(2), ThrowingValue(3)};
    ThrowingValue::throw_after = 0;
    try {
      c.emplace_back(100);
      assert(false);
    } catch (int) {
    }
    ThrowingValue::throw_after = -1;
    assert_inplace_vector_equal(c, {0, 1, 2, 3});
  }
}
#endif

int main(int, char**) {
  test<int>();
  static_assert(test<int>());
  test<Stringy>();
  test<AllocatingType>();

#ifndef TEST_HAS_NO_EXCEPTIONS
  test_exceptions();
#endif

  return 0;
}
