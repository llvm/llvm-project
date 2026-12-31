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
//   constexpr iterator emplace(const_iterator position, Args&&... args);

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
  constexpr A(int ii, int jj) : i(ii), j(jj) {}

  constexpr bool operator==(const A&) const = default;
};

template <typename T>
constexpr bool test() {
  for (int size = 0; size < 5; ++size) {
    for (int pos = 0; pos <= size; ++pos) {
      using C = std::inplace_vector<T, 5>;
      C c(std::from_range, std::views::iota(0, size));
      std::same_as<typename C::iterator> decltype(auto) it = c.emplace(c.cbegin() + pos, 100);
      assert(it == c.begin() + pos);

      assert(std::cmp_equal(c.size(), size + 1));
      assert(std::ranges::equal(std::ranges::subrange(c.begin(), c.begin() + pos), std::views::iota(0, pos)));
      assert(c[pos] == 100);
      assert(std::ranges::equal(std::ranges::subrange(c.begin() + pos + 1, c.end()), std::views::iota(pos, size)));
    }
  }

  {
    using C = std::inplace_vector<A, 5>;
    C c{A(1, 1), A(2, 2), A(3, 3)};
    std::same_as<typename C::iterator> decltype(auto) i = c.emplace(c.begin() + 1, 7, 8);
    assert(i == c.begin() + 1);
    assert(*i == A(7, 8));
    assert_inplace_vector_equal(c, {A(1, 1), A(7, 8), A(2, 2), A(3, 3)});
    i = c.emplace(c.begin()); // no arguments: value-initialized
    assert(i == c.begin());
    assert_inplace_vector_equal(c, {A(0, 0), A(1, 1), A(7, 8), A(2, 2), A(3, 3)});
  }

  {
    std::inplace_vector<T, 8> c{1, 2, 3};
    c.emplace(c.begin(), c.back());
    assert_inplace_vector_equal(c, {3, 1, 2, 3});
    c.emplace(c.begin() + 2, c[3]);
    assert_inplace_vector_equal(c, {3, 1, 3, 2, 3});
    c.emplace(c.end(), c.front());
    assert_inplace_vector_equal(c, {3, 1, 3, 2, 3, 3});
  }

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    { // LWG4147: Cpp17MoveInsertable and Cpp17MoveAssignable suffice
      std::inplace_vector<MoveOnly, 4> c;
      c.emplace_back(1);
      c.emplace_back(3);
      auto i = c.emplace(c.begin() + 1, 2);
      assert(i == c.begin() + 1);
      i = c.emplace(c.begin(), 0);
      assert(i == c.begin());
      assert(c[0].get() == 0 && c[1].get() == 1 && c[2].get() == 2 && c[3].get() == 3);
    }
    {
      std::inplace_vector<std::string, 4> c{"a", "c"};
      c.emplace(c.begin() + 1, 3, 'b');
      c.emplace(c.begin(), std::string(100, 'z'));
      assert_inplace_vector_equal(c, {std::string(100, 'z'), "a", "bbb", "c"});
    }
  }

  { // N == 1
    std::inplace_vector<T, 1> c;
    auto it = c.emplace(c.begin(), 1);
    assert(it == c.begin());
    assert_inplace_vector_equal(c, {1});
  }

  return true;
}

#ifndef TEST_HAS_NO_EXCEPTIONS
void test_exceptions() {
  { // N == 1
    std::inplace_vector<int, 1> c{1};
    assert_throws_bad_alloc([&] { c.emplace(c.begin(), 2); });
    assert_inplace_vector_equal(c, {1});
  }

  for (int pos = 0; pos <= 3; ++pos) {
    std::inplace_vector<int, 3> c{1, 2, 3};
    assert_throws_bad_alloc([&] { c.emplace(c.begin() + pos, 100); });
    assert_inplace_vector_equal(c, {1, 2, 3});
  }

  for_each_throw_point(
      [] {
        return std::inplace_vector<ThrowingValue, 5>{
            ThrowingValue(0), ThrowingValue(1), ThrowingValue(2), ThrowingValue(3)};
      },
      [](auto& c) { c.emplace(c.begin() + 2, 100); },
      [](auto& c, int) { assert(c.size() >= 2 && c[0] == 0 && c[1] == 1); });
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
