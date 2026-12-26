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

//    constexpr iterator& operator++();
//    constexpr void operator++(int);

#include <cassert>
#include <concepts>
#include <ranges>
#include <utility>

#include "test_iterators.h"

#include "../../range_adaptor_types.h"

template <class AsInputView>
constexpr void test_increment(AsInputView& view, int* buffer) {
  using Iterator = std::ranges::iterator_t<AsInputView>;

  { // ++it
    Iterator it = view.begin();

    std::same_as<Iterator&> decltype(auto) result = ++it;
    assert(&result == &it);
    assert(&*it == buffer + 1);
  }

  { // it++
    Iterator it = view.begin();

    static_assert(std::same_as<decltype(it++), void>);
    it++;
    assert(&*it == buffer + 1);
  }

  { // up to the end
    Iterator it = view.begin();

    ++it;
    it++;
    assert(&*it == buffer + 2);
    assert(it != view.end());

    ++it;
    assert(it == view.end());
  }
}

template <class Iter, class ConstIter>
constexpr void test() {
  using View        = BasicView<ConstIter, sentinel_wrapper<ConstIter>, Iter, sentinel_wrapper<Iter>>;
  using AsInputView = std::ranges::as_input_view<View>;

  // iterator<false> and iterator<true>
  static_assert(!std::same_as<std::ranges::iterator_t<AsInputView>, std::ranges::iterator_t<const AsInputView>>);

  int buffer[] = {1, 2, 3};
  AsInputView view{View{buffer}};

  test_increment(view, buffer);
  test_increment(std::as_const(view), buffer);
}

constexpr bool test() {
  test<cpp17_input_iterator<int*>, cpp17_input_iterator<const int*>>();
  test<cpp20_input_iterator<int*>, cpp20_input_iterator<const int*>>();
  test<forward_iterator<int*>, forward_iterator<const int*>>();
  test<bidirectional_iterator<int*>, bidirectional_iterator<const int*>>();
  test<random_access_iterator<int*>, random_access_iterator<const int*>>();
  test<contiguous_iterator<int*>, contiguous_iterator<const int*>>();
  test<int*, const int*>();

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
