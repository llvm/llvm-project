//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++26

// <ranges>

//   template<input_range V>
//     requires view<V>
//   template<bool Const>
//   class as_input_view<V>::iterator

//   friend constexpr bool operator==(const iterator& x, const sentinel_t<Base>& y);

#include <cassert>
#include <concepts>
#include <ranges>
#include <utility>

#include "test_iterators.h"

#include "../../range_adaptor_types.h"

template <class AsInputView>
constexpr void test_eq(AsInputView& view, AsInputView& empty_view) {
  {
    auto it   = view.begin();
    auto sent = view.end();

    std::same_as<bool> decltype(auto) result = it == sent;
    assert(!result);
    assert(!(sent == it));
    assert(it != sent);
    assert(sent != it);

    ++it;
    assert(!(it == sent));
    assert(!(sent == it));
    assert(it != sent);
    assert(sent != it);

    ++it;
    assert(it == sent);
    assert(sent == it);
    assert(!(it != sent));
    assert(!(sent != it));
  }

  {
    auto it   = empty_view.begin();
    auto sent = empty_view.end();

    assert(it == sent);
    assert(sent == it);
    assert(!(it != sent));
    assert(!(sent != it));
  }
}

template <class Iter,
          class ConstIter,
          class Sent      = sentinel_wrapper<Iter>,
          class ConstSent = sentinel_wrapper<ConstIter>>
constexpr void test() {
  using View          = BasicView<ConstIter, ConstSent, Iter, Sent>;
  using AsInputView   = std::ranges::as_input_view<View>;
  using Iterator      = std::ranges::iterator_t<AsInputView>;
  using ConstIterator = std::ranges::iterator_t<const AsInputView>;

  // iterator<false> and iterator<true>
  static_assert(!std::same_as<Iterator, ConstIterator>);

  // The sentinel type is the underlying view's
  static_assert(std::same_as<std::ranges::sentinel_t<AsInputView>, Sent>);
  static_assert(std::same_as<std::ranges::sentinel_t<const AsInputView>, ConstSent>);

  // An iterator is only comparable with a sentinel
  static_assert(!std::equality_comparable<Iterator>);
  static_assert(!std::equality_comparable<ConstIterator>);

  // LWG4226 is open: iterator<false> against the sentinel of the const view is not tested.

  int buffer[] = {1, 2};
  AsInputView view{View{buffer}};
  AsInputView empty_view{View{buffer, 0}};

  test_eq(view, empty_view);
  test_eq(std::as_const(view), std::as_const(empty_view));
}

constexpr bool test() {
  test<cpp17_input_iterator<int*>, cpp17_input_iterator<const int*>>();
  test<cpp20_input_iterator<int*>, cpp20_input_iterator<const int*>>();
  test<forward_iterator<int*>, forward_iterator<const int*>>();
  test<bidirectional_iterator<int*>, bidirectional_iterator<const int*>>();
  test<random_access_iterator<int*>, random_access_iterator<const int*>>();
  test<contiguous_iterator<int*>, contiguous_iterator<const int*>>();
  test<int*, const int*>();

  // Common underlying view: the sentinel is the underlying iterator
  test<forward_iterator<int*>, forward_iterator<const int*>, forward_iterator<int*>, forward_iterator<const int*>>();
  test<int*, const int*, int*, const int*>();

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
