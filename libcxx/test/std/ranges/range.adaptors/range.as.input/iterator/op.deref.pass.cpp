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

//    constexpr decltype(auto) operator*() const

#include <cassert>
#include <concepts>
#include <ranges>
#include <utility>

#include "test_iterators.h"

#include "../../range_adaptor_types.h"

template <class Iter, class ConstIter>
constexpr void test() {
  using View          = BasicView<ConstIter, sentinel_wrapper<ConstIter>, Iter, sentinel_wrapper<Iter>>;
  using AsInputView   = std::ranges::as_input_view<View>;
  using Iterator      = std::ranges::iterator_t<AsInputView>;
  using ConstIterator = std::ranges::iterator_t<const AsInputView>;

  // iterator<false> and iterator<true>
  static_assert(!std::same_as<Iterator, ConstIterator>);

  int buffer[] = {1, 2, 3};
  AsInputView view{View{buffer}};

  {
    Iterator it = view.begin();

    std::same_as<int&> decltype(auto) first = *it;
    assert(&first == buffer);

    ++it;
    std::same_as<int&> decltype(auto) second = *std::as_const(it);
    assert(&second == buffer + 1);
  }

  {
    ConstIterator it = std::as_const(view).begin();

    std::same_as<const int&> decltype(auto) first = *it;
    assert(&first == buffer);

    ++it;
    std::same_as<const int&> decltype(auto) second = *std::as_const(it);
    assert(&second == buffer + 1);
  }
}

constexpr bool test() {
  test<cpp17_input_iterator<int*>, cpp17_input_iterator<const int*>>();
  test<cpp20_input_iterator<int*>, cpp20_input_iterator<const int*>>();
  test<forward_iterator<int*>, forward_iterator<const int*>>();
  test<bidirectional_iterator<int*>, bidirectional_iterator<const int*>>();
  test<random_access_iterator<int*>, random_access_iterator<const int*>>();
  test<contiguous_iterator<int*>, contiguous_iterator<const int*>>();
  test<int*, const int*>();

  { // The underlying iterator returns a prvalue
    std::ranges::as_input_view view{std::views::iota(94, 96)};
    auto it = view.begin();

    std::same_as<int> decltype(auto) first = *it;
    assert(first == 94);

    ++it;
    std::same_as<int> decltype(auto) second = *std::as_const(it);
    assert(second == 95);
  }

  { // The underlying iterator returns an rvalue reference
    int buffer[] = {1, 2, 3};
    std::ranges::as_input_view view{std::views::as_rvalue(NonSimpleCommon{buffer})};
    auto it = view.begin();

    std::same_as<int&&> decltype(auto) first = *it;
    assert(&first == buffer);

    ++it;
    std::same_as<int&&> decltype(auto) second = *std::as_const(it);
    assert(&second == buffer + 1);
  }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
