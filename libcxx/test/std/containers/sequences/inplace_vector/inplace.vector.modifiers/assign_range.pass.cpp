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
//   constexpr void assign_range(R&& rg);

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
  test_sequence_assign_range<InplaceVector32<int>, Iter, Sent>([]([[maybe_unused]] auto&& c) {});

  const int src[] = {100, 101, 102, 103, 104, 105};
  static_assert(N < std::size(src));

  for (int size = 0; size <= N; ++size) {
    for (int count = 0; count <= N + 1; ++count) {
      std::inplace_vector<T, N> c(std::from_range, std::views::iota(0, size));
      auto rg = std::ranges::subrange(Iter(src), Sent(Iter(src + count)));

      if (count <= N) {
        c.assign_range(rg);
        assert_inplace_vector_equal(c, std::views::iota(100, 100 + count));
      } else {
#ifndef TEST_HAS_NO_EXCEPTIONS
        // [inplace.vector.overview]/4: bad_alloc when the result would exceed the capacity. The state of the
        // inplace_vector afterwards is unspecified.
        if (!TEST_IS_CONSTANT_EVALUATED)
          assert_throws_bad_alloc([&] { c.assign_range(rg); });
#endif
      }
    }
  }
}

template <typename T, int N>
constexpr bool test() {
  static_assert(test_constraints_assign_range<InplaceVector32, int, double>());

  test_iterators<T, N, cpp20_input_iterator<const int*>, sentinel_wrapper<cpp20_input_iterator<const int*> > >();
  test_iterators<T, N, forward_iterator<const int*>, sentinel_wrapper<forward_iterator<const int*> > >();
  test_iterators<T, N, const int*, const int*>();

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    test_sequence_assign_range_move_only<InplaceVector32>();
  }

  {
    int in[] = {6, 7, 8};
    std::inplace_vector<T, 8> c{1, 2, 3, 4, 5};
    c.assign_range(in);
    assert_inplace_vector_equal(c, in);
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
  {
    // The state of the container after an exception is unspecified.
    for_each_throw_point(
        [] {
          return std::pair{
              std::inplace_vector<ThrowingValue, 4>{ThrowingValue(0), ThrowingValue(1)},
              std::inplace_vector<ThrowingValue, 4>{ThrowingValue(100), ThrowingValue(101), ThrowingValue(102)}};
        },
        [](auto& p) { p.first.assign_range(p.second); },
        [](auto&, int) {});
  }
#endif

  return 0;
}
