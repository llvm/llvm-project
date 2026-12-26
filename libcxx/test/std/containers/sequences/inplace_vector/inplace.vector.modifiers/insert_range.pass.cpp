//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++26
// UNSUPPORTED: libcpp-has-no-experimental-inplace-vector
// ADDITIONAL_COMPILE_FLAGS(has-fconstexpr-steps): -fconstexpr-steps=2000000

// <inplace_vector>

// template<container-compatible-range<T> R>
//   constexpr iterator insert_range(const_iterator position, R&& rg);

#include <cassert>
#include <concepts>
#include <inplace_vector>
#include <iterator>
#include <ranges>
#include <utility>

#include "../../insert_range_sequence_containers.h"
#include "../common.h"
#include "test_macros.h"

template <class T, class Iter, class Sent>
constexpr void test_iterators() {
  const int src[] = {100, 101, 102, 103, 104};
  for (int size = 0; size <= 5; ++size) {
    for (int pos = 0; pos <= size; ++pos) {
      for (int count = 0; count <= 5 - size; ++count) {
        using C = std::inplace_vector<T, 5>;
        C c(std::from_range, std::views::iota(0, size));
        auto rg = std::ranges::subrange(Iter(src), Sent(Iter(src + count)));

        std::same_as<typename C::iterator> decltype(auto) it = c.insert_range(c.cbegin() + pos, rg);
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
    const int one[] = {1};
    std::inplace_vector<T, 1> c;
    assert(c.insert_range(c.begin(), std::ranges::subrange(Iter(src), Sent(Iter(src)))) == c.begin());
    assert(c.empty());
    assert(c.insert_range(c.begin(), std::ranges::subrange(Iter(one), Sent(Iter(one + 1)))) == c.begin());
    assert_inplace_vector_equal(c, {1});
    assert(c.insert_range(c.end(), std::ranges::subrange(Iter(src), Sent(Iter(src)))) == c.end());
    assert_inplace_vector_equal(c, {1});
  }
  { // N == 0
    std::inplace_vector<T, 0> c;
    assert(c.insert_range(c.begin(), std::ranges::subrange(Iter(src), Sent(Iter(src)))) == c.begin());
    assert(c.empty());
  }
}

#ifndef TEST_HAS_NO_EXCEPTIONS
template <class Iter, class Sent>
void test_exceptions() {
  const int src[] = {100, 101, 102, 103, 104, 105, 106};

  { // N == 1
    std::inplace_vector<int, 1> c{1};
    assert_throws_bad_alloc([&] { c.insert_range(c.begin(), std::ranges::subrange(Iter(src), Sent(Iter(src + 1)))); });
    assert_inplace_vector_equal(c, {1});
  }

  for (int pos = 0; pos <= 4; ++pos) {
    for (int count = 2; count <= 7; ++count) {
      std::inplace_vector<int, 5> c{0, 1, 2, 3};
      auto rg = std::ranges::subrange(Iter(src), Sent(Iter(src + count)));
      assert_throws_bad_alloc([&] { c.insert_range(c.begin() + pos, rg); });
      assert_inplace_vector_equal(c, {0, 1, 2, 3});
    }
  }

  for_each_throw_point(
      [] {
        return std::inplace_vector<ThrowingValue, 6>{
            ThrowingValue(0), ThrowingValue(1), ThrowingValue(2), ThrowingValue(3)};
      },
      [&](auto& c) {
        auto rg = std::ranges::subrange(Iter(src), Sent(Iter(src + 2))) |
                  std::views::transform([](int i) { return ThrowingValue(i); });
        c.insert_range(c.begin() + 2, rg);
      },
      [](auto& c, int) { assert(c.size() >= 2 && c[0] == 0 && c[1] == 1); });

  // An exception thrown while constructing an element from the range has no effects.
  for (int n = 0; n != 2; ++n) {
    ThrowingValue::reset();
    {
      std::inplace_vector<ThrowingValue, 6> c{0, 1, 2, 3};
      ThrowingValue::throw_after_conversions = n;
      try {
        c.insert_range(c.begin() + 2, std::ranges::subrange(Iter(src), Sent(Iter(src + 2))));
        assert(false);
      } catch (int) {
      }
      ThrowingValue::throw_after_conversions = -1;
      assert_inplace_vector_equal(c, {0, 1, 2, 3});
    }
    assert(ThrowingValue::alive == 0);
  }
}
#endif

template <typename T>
constexpr bool test() {
  static_assert(test_constraints_insert_range<InplaceVector32, int, double>());

  test_iterators<T, cpp20_input_iterator<const int*>, sentinel_wrapper<cpp20_input_iterator<const int*> > >();
  test_iterators<T, forward_iterator<const int*>, sentinel_wrapper<forward_iterator<const int*> > >();
  test_iterators<T, const int*, const int*>();

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    test_sequence_insert_range_move_only<InplaceVector32>();
  }

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    struct Wrapper {
      constexpr Wrapper(int n) : n_(n) {}
      void operator=(int) = delete;

      int n_;
    };

    int a[]{1, 2, 3, 4, 5};
    std::inplace_vector<Wrapper, 8> c;
    c.insert_range(c.end(), a);
    assert(c.size() == std::size(a));
    for (std::size_t i = 0; i != std::size(a); ++i)
      assert(c[i].n_ == a[i]);
  }

  return true;
}

int main(int, char**) {
  test<int>();
  static_assert(test<int>());
  test<Stringy>();
  test<AllocatingType>();

#ifndef TEST_HAS_NO_EXCEPTIONS
  test_exceptions<cpp20_input_iterator<const int*>, sentinel_wrapper<cpp20_input_iterator<const int*> > >();
  test_exceptions<forward_iterator<const int*>, sentinel_wrapper<forward_iterator<const int*> > >();
  test_exceptions<const int*, const int*>();
#endif

  return 0;
}
