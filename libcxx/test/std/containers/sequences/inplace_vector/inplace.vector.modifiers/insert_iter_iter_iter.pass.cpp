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

// template<class InputIterator>
//   constexpr iterator insert(const_iterator position, InputIterator first, InputIterator last);

#include <cassert>
#include <concepts>
#include <inplace_vector>
#include <iterator>
#include <ranges>
#include <utility>

#include "../common.h"
#include "test_iterators.h"
#include "test_macros.h"

namespace adl {
struct S {};
void make_move_iterator(S*) {}
} // namespace adl

struct ExplicitFromInt {
  int value;
  constexpr explicit ExplicitFromInt(int v) : value(v) {}
};

template <class T, class Iter>
constexpr void test_iterators() {
  int src[] = {100, 101, 102, 103, 104};
  for (int size = 0; size <= 5; ++size) {
    for (int pos = 0; pos <= size; ++pos) {
      for (int count = 0; count <= 5 - size; ++count) {
        using C = std::inplace_vector<T, 5>;
        C c(std::from_range, std::views::iota(0, size));
        std::same_as<typename C::iterator> decltype(auto) it = c.insert(c.cbegin() + pos, Iter(src), Iter(src + count));
        assert(it == c.begin() + pos);

        assert(std::cmp_equal(c.size(), size + count));
        assert(std::ranges::equal(std::ranges::subrange(c.begin(), c.begin() + pos), std::views::iota(0, pos)));
        assert(std::ranges::equal(
            std::ranges::subrange(c.begin() + pos, c.begin() + pos + count), std::views::iota(100, 100 + count)));
        assert(
            std::ranges::equal(std::ranges::subrange(c.begin() + pos + count, c.end()), std::views::iota(pos, size)));
      }
    }
  }
  { // N == 1
    int one[] = {1};
    std::inplace_vector<T, 1> c;
    assert(c.insert(c.begin(), Iter(src), Iter(src)) == c.begin());
    assert(c.empty());
    assert(c.insert(c.begin(), Iter(one), Iter(one + 1)) == c.begin());
    assert_inplace_vector_equal(c, {1});
    assert(c.insert(c.end(), Iter(src), Iter(src)) == c.end());
    assert_inplace_vector_equal(c, {1});
  }
  { // N == 0
    std::inplace_vector<T, 0> c;
    assert(c.insert(c.begin(), Iter(src), Iter(src)) == c.begin());
    assert(c.empty());
  }
}

template <typename T>
constexpr bool test() {
  test_iterators<T, cpp17_input_iterator<int*> >();
  test_iterators<T, forward_iterator<int*> >();
  test_iterators<T, bidirectional_iterator<int*> >();
  test_iterators<T, random_access_iterator<int*> >();
  test_iterators<T, int*>();

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    struct Wrapper {
      constexpr Wrapper(int n) : n_(n) {}
      void operator=(int) = delete;
      int n_;
    };

    int a[] = {1, 2, 3};
    std::inplace_vector<Wrapper, 4> c;
    c.insert(c.end(), a, a + 3);
    assert(c.size() == 3);
    assert(c[0].n_ == 1);
    assert(c[1].n_ == 2);
    assert(c[2].n_ == 3);
  }

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    int a[] = {1, 2, 3};
    std::inplace_vector<ExplicitFromInt, 4> c;
    c.insert(c.end(), cpp17_input_iterator<int*>(a), cpp17_input_iterator<int*>(a + 3));
    assert(c.size() == 3 && c[0].value == 1 && c[2].value == 3);
  }
  {
    std::inplace_vector<adl::S, 4> s;
    s.insert(s.end(), cpp17_input_iterator<adl::S*>(nullptr), cpp17_input_iterator<adl::S*>(nullptr));
  }

  return true;
}

#ifndef TEST_HAS_NO_EXCEPTIONS
template <class Iter>
void test_exceptions() {
  int src[] = {100, 101, 102, 103, 104, 105, 106};

  { // N == 1
    std::inplace_vector<int, 1> c{1};
    assert_throws_bad_alloc([&] { c.insert(c.begin(), Iter(src), Iter(src + 1)); });
    assert_inplace_vector_equal(c, {1});
  }

  for (int pos = 0; pos <= 4; ++pos) {
    for (int count = 2; count <= 7; ++count) {
      std::inplace_vector<int, 5> c{0, 1, 2, 3};
      assert_throws_bad_alloc([&] { c.insert(c.begin() + pos, Iter(src), Iter(src + count)); });
      assert_inplace_vector_equal(c, {0, 1, 2, 3});
    }
  }

  for_each_throw_point(
      [] {
        return std::inplace_vector<ThrowingValue, 6>{
            ThrowingValue(0), ThrowingValue(1), ThrowingValue(2), ThrowingValue(3)};
      },
      [&](auto& c) { c.insert(c.begin() + 2, Iter(src), Iter(src + 2)); },
      [](auto& c, int) { assert(c.size() >= 2 && c[0] == 0 && c[1] == 1); });

  // An exception thrown while constructing an element from *first has no effects.
  for (int n = 0; n != 2; ++n) {
    ThrowingValue::reset();
    {
      std::inplace_vector<ThrowingValue, 6> c{0, 1, 2, 3};
      ThrowingValue::throw_after_conversions = n;
      try {
        c.insert(c.begin() + 2, Iter(src), Iter(src + 2));
        assert(false);
      } catch (int) {
      }
      ThrowingValue::throw_after_conversions = -1;
      assert_inplace_vector_equal(c, {0, 1, 2, 3});
    }
    assert(ThrowingValue::alive == 0);
  }

  if constexpr (!std::random_access_iterator<Iter>) {
    using It = throwing_iterator<ThrowingValue, typename std::iterator_traits<Iter>::iterator_category>;
    ThrowingValue::reset();
    {
      ThrowingValue values[] = {ThrowingValue(10), ThrowingValue(11)};
      std::inplace_vector<ThrowingValue, 6> c;
      c.emplace_back(1);
      c.emplace_back(2);
      try {
        c.insert(c.begin() + 1, It(values), It(values + 2, 2));
        assert(false);
      } catch (int) {
      }
      assert(c.size() >= 1 && c[0] == 1);
    }
    assert(ThrowingValue::alive == 0);
  }
}
#endif

int main(int, char**) {
  test<int>();
  static_assert(test<int>());
  test<Stringy>();
  test<AllocatingType>();

#ifndef TEST_HAS_NO_EXCEPTIONS
  test_exceptions<cpp17_input_iterator<int*> >();
  test_exceptions<forward_iterator<int*> >();
  test_exceptions<int*>();
#endif

  return 0;
}
