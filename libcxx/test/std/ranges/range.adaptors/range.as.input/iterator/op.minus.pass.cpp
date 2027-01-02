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

//    friend constexpr difference_type operator-(const sentinel_t<Base>& y, const iterator& x)
//      requires sized_sentinel_for<sentinel_t<Base>, iterator_t<Base>>;
//    friend constexpr difference_type operator-(const iterator& x, const sentinel_t<Base>& y)
//      requires sized_sentinel_for<sentinel_t<Base>, iterator_t<Base>>;

#include <cassert>
#include <concepts>
#include <ranges>
#include <utility>

#include "test_iterators.h"

#include "../../range_adaptor_types.h"

template <class T, class U>
concept HasMinus = requires(const T& t, const U& u) { t - u; };

template <class Difference, class AsInputView>
constexpr void test_minus(AsInputView& view) {
  auto it   = view.begin();
  auto sent = view.end();

  std::same_as<Difference> decltype(auto) sent_minus_it = sent - it;
  assert(sent_minus_it == 3);
  std::same_as<Difference> decltype(auto) it_minus_sent = it - sent;
  assert(it_minus_sent == -3);

  ++it;
  assert(sent - it == 2);
  assert(it - sent == -2);

  ++it;
  ++it;
  assert(sent - it == 0);
  assert(it - sent == 0);
}

template <class Iter, class ConstIter, class Sent = sized_sentinel<Iter>, class ConstSent = sized_sentinel<ConstIter>>
constexpr void test() {
  using View          = BasicView<ConstIter, ConstSent, Iter, Sent>;
  using AsInputView   = std::ranges::as_input_view<View>;
  using Iterator      = std::ranges::iterator_t<AsInputView>;
  using ConstIterator = std::ranges::iterator_t<const AsInputView>;

  // iterator<false> and iterator<true>
  static_assert(!std::same_as<Iterator, ConstIterator>);

  static_assert(HasMinus<Iterator, Sent>);
  static_assert(HasMinus<Sent, Iterator>);
  static_assert(HasMinus<ConstIterator, ConstSent>);
  static_assert(HasMinus<ConstSent, ConstIterator>);

  // No iterator minus iterator
  static_assert(!HasMinus<Iterator, Iterator>);
  static_assert(!HasMinus<ConstIterator, ConstIterator>);

  int buffer[] = {1, 2, 3};
  AsInputView view{View{buffer}};

  test_minus<std::ranges::range_difference_t<View>>(view);
  test_minus<std::ranges::range_difference_t<const View>>(std::as_const(view));
}

template <class Iter,
          class ConstIter,
          class Sent      = sentinel_wrapper<Iter>,
          class ConstSent = sentinel_wrapper<ConstIter>>
constexpr void test_not_sized() {
  using View          = BasicView<ConstIter, ConstSent, Iter, Sent>;
  using AsInputView   = std::ranges::as_input_view<View>;
  using Iterator      = std::ranges::iterator_t<AsInputView>;
  using ConstIterator = std::ranges::iterator_t<const AsInputView>;

  static_assert(!HasMinus<Iterator, Sent>);
  static_assert(!HasMinus<Sent, Iterator>);
  static_assert(!HasMinus<ConstIterator, ConstSent>);
  static_assert(!HasMinus<ConstSent, ConstIterator>);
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
  test<random_access_iterator<int*>,
       random_access_iterator<const int*>,
       random_access_iterator<int*>,
       random_access_iterator<const int*>>();
  test<int*, const int*, int*, const int*>();

  { // Only the const overloads of the underlying view are sized
    using View        = BasicView<const int*, sized_sentinel<const int*>, int*, sentinel_wrapper<int*>>;
    using AsInputView = std::ranges::as_input_view<View>;

    static_assert(!HasMinus<std::ranges::iterator_t<AsInputView>, std::ranges::sentinel_t<AsInputView>>);
    static_assert(!HasMinus<std::ranges::sentinel_t<AsInputView>, std::ranges::iterator_t<AsInputView>>);
    static_assert(HasMinus<std::ranges::iterator_t<const AsInputView>, std::ranges::sentinel_t<const AsInputView>>);
    static_assert(HasMinus<std::ranges::sentinel_t<const AsInputView>, std::ranges::iterator_t<const AsInputView>>);
  }

  { // Only the non-const overloads of the underlying view are sized
    using View        = BasicView<const int*, sentinel_wrapper<const int*>, int*, sized_sentinel<int*>>;
    using AsInputView = std::ranges::as_input_view<View>;

    static_assert(HasMinus<std::ranges::iterator_t<AsInputView>, std::ranges::sentinel_t<AsInputView>>);
    static_assert(HasMinus<std::ranges::sentinel_t<AsInputView>, std::ranges::iterator_t<AsInputView>>);
    static_assert(!HasMinus<std::ranges::iterator_t<const AsInputView>, std::ranges::sentinel_t<const AsInputView>>);
    static_assert(!HasMinus<std::ranges::sentinel_t<const AsInputView>, std::ranges::iterator_t<const AsInputView>>);
  }

  // !sized_sentinel_for<sentinel_t<Base>, iterator_t<Base>>
  test_not_sized<cpp20_input_iterator<int*>, cpp20_input_iterator<const int*>>();
  test_not_sized<int*, const int*>();
  test_not_sized<forward_iterator<int*>,
                 forward_iterator<const int*>,
                 forward_iterator<int*>,
                 forward_iterator<const int*>>();

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
