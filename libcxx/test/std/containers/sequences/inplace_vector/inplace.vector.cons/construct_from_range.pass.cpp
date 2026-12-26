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

// template<container-compatible-range<T> R>
//   constexpr inplace_vector(from_range_t, R&& rg);

#include <array>
#include <cassert>
#include <inplace_vector>
#include <iterator>
#include <ranges>

#include "../common.h"
#include "../../../from_range_helpers.h"
#include "MoveOnly.h"
#include "almost_satisfies_types.h"
#include "test_iterators.h"
#include "test_macros.h"

template <class Container, class Range>
concept HasFromRangeCtr = requires(Range&& range) { Container(std::from_range, std::forward<Range>(range)); };

template <class T, std::size_t N, class U>
constexpr bool test_constraints() {
  using C = std::inplace_vector<T, N>;
  // Input range with the same value type.
  static_assert(HasFromRangeCtr<C, InputRange<T>>);
  // Input range with a convertible value type.
  static_assert(HasFromRangeCtr<C, InputRange<U>>);
  // Input range with a non-convertible value type.
  static_assert(!HasFromRangeCtr<C, InputRange<Empty>>);
  // Not an input range.
  static_assert(!HasFromRangeCtr<C, InputRangeNotDerivedFrom>);
  static_assert(!HasFromRangeCtr<C, InputRangeNotIndirectlyReadable>);
  static_assert(!HasFromRangeCtr<C, InputRangeNotInputOrOutputIterator>);
  return true;
}

template <class T, class Iter, class Sent, std::size_t N>
constexpr void test_with_input(std::array<int, N> input) {
  {
    auto in = wrap_input<Iter, Sent>(input);
    std::inplace_vector<T, 8> c(std::from_range, in);
    assert(c.size() == N);
    assert(std::ranges::equal(input, c));
  }
  { // filled exactly to capacity
    auto in = wrap_input<Iter, Sent>(input);
    std::inplace_vector<T, N> c(std::from_range, in);
    assert(c.size() == N);
    assert(std::ranges::equal(input, c));
  }
}

template <class T, class Iter, class Sent>
constexpr void test_iterators() {
  test_with_input<T, Iter, Sent>(std::array{0, 5, 12, 7, 1, 8, 26});
  test_with_input<T, Iter, Sent>(std::array<int, 0>{});
  test_with_input<T, Iter, Sent>(std::array{5}); // includes N == 1
}

template <typename T>
constexpr bool test() {
  static_assert(test_constraints<int, 8, double>());
  static_assert(test_constraints<int, 0, double>());

  test_iterators<T, cpp20_input_iterator<int*>, sentinel_wrapper<cpp20_input_iterator<int*>>>();
  test_iterators<T, forward_iterator<int*>, sentinel_wrapper<forward_iterator<int*>>>();
  test_iterators<T, forward_iterator<int*>, forward_iterator<int*>>();
  test_iterators<T, bidirectional_iterator<int*>, bidirectional_iterator<int*>>();
  test_iterators<T, random_access_iterator<int*>, random_access_iterator<int*>>();
  test_iterators<T, random_access_iterator<int*>, sized_sentinel<random_access_iterator<int*>>>();
  test_iterators<T, contiguous_iterator<int*>, contiguous_iterator<int*>>();
  test_iterators<T, int*, int*>();

  { // input-only sized range
    using Iter = cpp20_input_iterator<int*>;
    int a[]    = {1, 2, 3, 4};
    auto r     = std::views::counted(Iter(a), 4);
    std::inplace_vector<T, 8> c(std::from_range, r);
    assert_inplace_vector_equal(c, a);
  }
  { // range with a different (convertible) value type
    int a[] = {1, 2, 3};
    std::inplace_vector<long, 4> c(std::from_range, a);
    assert_inplace_vector_equal(c, {1L, 2L, 3L});
  }
  { // N == 0 with a statically sized empty range
    std::array<int, 0> arr{};
    std::inplace_vector<T, 0> c(std::from_range, arr);
    assert(c.empty());
  }
  {
    // LWG4396: a statically sized range of exactly N elements
    std::array<int, 5> arr{1, 2, 3, 4, 5};
    std::inplace_vector<T, 5> c(std::from_range, arr);
    assert_inplace_vector_equal(c, arr);
  }

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    { // move-only elements
      MoveOnly input[5];
      std::ranges::subrange in(std::move_iterator{input}, std::move_iterator{input + 5});
      std::inplace_vector<MoveOnly, 5> c(std::from_range, in);
      assert(c.size() == 5);
    }
    {
      int alive = 0;
      {
        std::inplace_vector<AliveTracker, 4> src{
            AliveTracker(alive, 1), AliveTracker(alive, 2), AliveTracker(alive, 3)};
        std::inplace_vector<AliveTracker, 4> c(std::from_range, src);
        assert_inplace_vector_equal(c, {1, 2, 3});
        assert_inplace_vector_equal(src, {1, 2, 3});
        assert(alive == 6);
      }
      assert(alive == 0);
    }
  }

  return true;
}
#ifndef TEST_HAS_NO_EXCEPTIONS
void test_exceptions() {
  {
    int a[] = {1, 2, 3, 4, 5};
    auto r  = std::ranges::subrange(a, a + 5);
    assert_throws_bad_alloc([&] { std::inplace_vector<int, 4> c(std::from_range, r); });
    assert_throws_bad_alloc([&] { std::inplace_vector<int, 1> c(std::from_range, r); });
    assert_throws_bad_alloc([&] { std::inplace_vector<int, 0> c(std::from_range, r); });
  }
  { // input-only range
    int a[] = {1, 2, 3, 4, 5};
    auto r  = std::ranges::subrange(cpp20_input_iterator<int*>(a), sentinel_wrapper(cpp20_input_iterator<int*>(a + 5)));
    assert_throws_bad_alloc([&] { std::inplace_vector<int, 4> c(std::from_range, r); });
  }
  { // non-sized forward range
    auto r = std::views::iota(1) | std::views::take_while([](int i) { return i < 6; });
    assert_throws_bad_alloc([&] { std::inplace_vector<int, 4> c(std::from_range, r); });
  }
  {
    int alive = 0;
    {
      std::inplace_vector<AliveTracker, 4> src{
          AliveTracker(alive, 1), AliveTracker(alive, 2), AliveTracker(alive, 3), AliveTracker(alive, 4)};
      auto r = std::ranges::subrange(cpp20_input_iterator<AliveTracker*>(src.data()),
                                     sentinel_wrapper(cpp20_input_iterator<AliveTracker*>(src.data() + 4)));
      assert_throws_bad_alloc([&] { std::inplace_vector<AliveTracker, 3> c(std::from_range, r); });
      assert(alive == 4);
    }
    assert(alive == 0);
  }

  // An exception thrown while copying an element propagates
  for_each_throw_point(
      [] { return std::inplace_vector<ThrowingValue, 4>{ThrowingValue(1), ThrowingValue(2), ThrowingValue(3)}; },
      [](auto& src) { [[maybe_unused]] std::inplace_vector<ThrowingValue, 4> c(std::from_range, src); },
      [](auto&, int) {});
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
