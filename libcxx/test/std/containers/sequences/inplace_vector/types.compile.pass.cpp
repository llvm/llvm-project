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

// template<class T, size_t N> class inplace_vector;

#include <concepts>
#include <cstddef>
#include <inplace_vector>
#include <iterator>
#include <ranges>
#include <type_traits>

#include "test_macros.h"
#include "../../Copyable.h"

template <class T, std::size_t _Cap>
void test() {
  using C = std::inplace_vector<T, _Cap>;

  static_assert(std::is_same_v<typename C::value_type, T>);
  static_assert(std::is_same_v<typename C::reference, T&>);
  static_assert(std::is_same_v<typename C::const_reference, const T&>);
  static_assert(std::is_same_v<typename C::pointer, T*>);
  static_assert(std::is_same_v<typename C::const_pointer, const T*>);
  static_assert(std::is_same_v<typename C::size_type, std::size_t>);
  static_assert(std::is_same_v<typename C::difference_type, std::ptrdiff_t>);
  static_assert(std::is_same_v<typename C::reverse_iterator, std::reverse_iterator<typename C::iterator> >);
  static_assert(std::is_same_v<typename C::const_reverse_iterator, std::reverse_iterator<typename C::const_iterator> >);

  static_assert(std::contiguous_iterator<typename C::iterator>);
  static_assert(std::contiguous_iterator<typename C::const_iterator>);
  static_assert(std::same_as<typename std::iterator_traits<typename C::iterator>::iterator_category,
                             std::random_access_iterator_tag>);
  static_assert(std::same_as<typename std::iterator_traits<typename C::const_iterator>::iterator_category,
                             std::random_access_iterator_tag>);

  // [container.reqmts]: iterator / const_iterator agree with the container's member types.
  static_assert(std::is_same_v<std::iter_value_t<typename C::iterator>, T>);
  static_assert(std::is_same_v<std::iter_value_t<typename C::const_iterator>, T>);
  static_assert(std::is_same_v<std::iter_reference_t<typename C::iterator>, T&>);
  static_assert(std::is_same_v<std::iter_reference_t<typename C::const_iterator>, const T&>);
  static_assert(std::is_same_v<std::iter_difference_t<typename C::iterator>, typename C::difference_type>);
  static_assert(std::is_same_v<std::iter_difference_t<typename C::const_iterator>, typename C::difference_type>);

  // [container.reqmts]: iterator is convertible to const_iterator, but not the other way around.
  static_assert(std::is_convertible_v<typename C::iterator, typename C::const_iterator>);
  static_assert(!std::is_convertible_v<typename C::const_iterator, typename C::iterator>);
  static_assert(std::is_convertible_v<typename C::reverse_iterator, typename C::const_reverse_iterator>);
  static_assert(!std::is_convertible_v<typename C::const_reverse_iterator, typename C::reverse_iterator>);

  // [inplace.vector.overview]/2: push_front, prepend_range, pop_front, and emplace_front are not provided.
  static_assert(!requires(C& c, const T& t) { c.push_front(t); });
  static_assert(!requires(C& c, T* p) { c.prepend_range(std::ranges::subrange(p, p)); });
  static_assert(!requires(C& c) { c.pop_front(); });
  static_assert(!requires(C& c) { c.emplace_front(); });

  // [inplace.vector.overview]: max_size(), capacity(), reserve() and shrink_to_fit() are static.
  static_assert(C::max_size() == _Cap);
  static_assert(C::capacity() == _Cap);
  static_assert(requires { C::reserve(0); });
  static_assert(requires { C::shrink_to_fit(); });
}

int main(int, char**) {
  test<int, 0>();
  test<int, 42>();
  test<int*, 42>();
  test<Copyable, 0>();
  test<Copyable, 42>();

  return 0;
}
