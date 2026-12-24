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
//   constexpr void append_range(R&& rg);

#include <cassert>
#include <inplace_vector>
#include <iterator>
#include <ranges>
#include <utility>

#include "../../insert_range_sequence_containers.h"
#include "../common.h"
#include "test_macros.h"

template <class T, int N, class Iter, class Sent>
constexpr void test_iterators() {
  test_sequence_append_range<InplaceVector32<int>, Iter, Sent>([]([[maybe_unused]] auto&& c) {});

  const int src[] = {100, 101, 102, 103, 104, 105};
  static_assert(N < std::size(src));

  for (int size = 0; size <= N; ++size) {
    for (int count = 0; count <= N + 1; ++count) {
      std::inplace_vector<T, N> c(std::from_range, std::views::iota(0, size));
      auto rg = std::ranges::subrange(Iter(src), Sent(Iter(src + count)));

      if (size + count <= N) {
        c.append_range(rg);
        assert(std::cmp_equal(c.size(), size + count));
        assert(std::ranges::equal(std::ranges::subrange(c.begin(), c.begin() + size), std::views::iota(0, size)));
        assert(
            std::ranges::equal(std::ranges::subrange(c.begin() + size, c.end()), std::views::iota(100, 100 + count)));
      } else {
#ifndef TEST_HAS_NO_EXCEPTIONS
        // [inplace.vector.overview]/4: bad_alloc when the result would exceed the capacity, with no effects.
        if (!TEST_IS_CONSTANT_EVALUATED) {
          assert_throws_bad_alloc([&] { c.append_range(rg); });
          assert_inplace_vector_equal(c, std::views::iota(0, size));
        }
#endif
      }
    }
  }
}

#ifndef TEST_HAS_NO_EXCEPTIONS
template <class Iter, class Sent>
void test_exceptions() {
  const int src[] = {100, 101, 102, 103, 104, 105, 106};

  // Appending to {0, 1, 2}, where the elements are produced by the range: whichever element or
  // iterator operation throws, the existing elements are not modified.
  for_each_throw_point(
      [] { return std::inplace_vector<ThrowingValue, 6>{ThrowingValue(0), ThrowingValue(1), ThrowingValue(2)}; },
      [&](auto& c) {
        auto rg = std::ranges::subrange(Iter(src), Sent(Iter(src + 3))) |
                  std::views::transform([](int i) { return ThrowingValue(i); });
        c.append_range(rg);
      },
      [](auto& c, int) { assert(c.size() >= 3 && c[0] == 0 && c[1] == 1 && c[2] == 2); });

  // An exception thrown while constructing an element from the range has no effects.
  for (int n = 0; n != 2; ++n) {
    ThrowingValue::reset();
    {
      std::inplace_vector<ThrowingValue, 6> c{0, 1, 2, 3};
      ThrowingValue::throw_after_conversions = n;
      try {
        c.append_range(std::ranges::subrange(Iter(src), Sent(Iter(src + 2))));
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

template <typename T, int N>
constexpr bool test() {
  static_assert(test_constraints_append_range<InplaceVector32, int, double>());

  test_iterators<T, N, cpp20_input_iterator<const int*>, sentinel_wrapper<cpp20_input_iterator<const int*> > >();
  test_iterators<T, N, forward_iterator<const int*>, sentinel_wrapper<forward_iterator<const int*> > >();
  test_iterators<T, N, const int*, const int*>();

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    test_sequence_append_range_move_only<InplaceVector32>();
    test_sequence_append_range_emplace_constructible_and_move_insertable<InplaceVector32>();
  }

  return true;
}

int main(int, char**) {
  test<int, 0>();
  static_assert(test<int, 0>());
  test<int, 1>();
  static_assert(test<int, 1>());
  test<int, 2>();
  static_assert(test<int, 2>());
  test<int, 3>();
  static_assert(test<int, 3>());
  test<int, 5>();
  static_assert(test<int, 5>());

  test<Stringy, 0>();
  test<Stringy, 1>();
  test<Stringy, 2>();
  test<Stringy, 3>();
  test<Stringy, 5>();

  test<AllocatingType, 0>();
  test<AllocatingType, 1>();
  test<AllocatingType, 2>();
  test<AllocatingType, 3>();
  test<AllocatingType, 5>();

#ifndef TEST_HAS_NO_EXCEPTIONS
  test_exceptions<cpp20_input_iterator<const int*>, sentinel_wrapper<cpp20_input_iterator<const int*> > >();
  test_exceptions<forward_iterator<const int*>, sentinel_wrapper<forward_iterator<const int*> > >();
  test_exceptions<const int*, const int*>();

  // Appending copies of the elements of another inplace_vector to {0, 1, 2, 3}: whichever element
  // operation throws, the existing elements are not modified.
  for_each_throw_point(
      [] {
        return std::pair{std::inplace_vector<ThrowingValue, 6>{
                             ThrowingValue(0), ThrowingValue(1), ThrowingValue(2), ThrowingValue(3)},
                         std::inplace_vector<ThrowingValue, 2>{ThrowingValue(100), ThrowingValue(101)}};
      },
      [](auto& p) {
        auto& [c, in] = p;
        c.append_range(in);
      },
      [](auto& p, int) {
        auto& c = p.first;
        assert(c.size() >= 4 && c[0] == 0 && c[1] == 1 && c[2] == 2 && c[3] == 3);
      });
#endif

  return 0;
}
