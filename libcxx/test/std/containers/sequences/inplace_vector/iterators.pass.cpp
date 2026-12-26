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

// iterator       begin() noexcept;
// iterator       end() noexcept;
// const_iterator begin() const noexcept;
// const_iterator end() const noexcept;
// const_iterator cbegin() const noexcept;
// const_iterator cend() const noexcept;

#include <cassert>
#include <compare>
#include <concepts>
#include <inplace_vector>

#include "common.h"
#include "test_macros.h"

struct A {
  int first;
  int second;
};

template <typename T>
constexpr bool test() {
  {
    using C = std::inplace_vector<T, 8>;
    C c;
    const C& cc = c;
    ASSERT_SAME_TYPE(typename C::iterator, decltype(c.begin()));
    ASSERT_SAME_TYPE(typename C::iterator, decltype(c.end()));
    ASSERT_SAME_TYPE(typename C::const_iterator, decltype(cc.begin()));
    ASSERT_SAME_TYPE(typename C::const_iterator, decltype(cc.end()));
    ASSERT_SAME_TYPE(typename C::const_iterator, decltype(c.cbegin()));
    ASSERT_SAME_TYPE(typename C::const_iterator, decltype(c.cend()));
    ASSERT_NOEXCEPT(c.begin());
    ASSERT_NOEXCEPT(c.end());
    ASSERT_NOEXCEPT(cc.begin());
    ASSERT_NOEXCEPT(cc.end());
    ASSERT_NOEXCEPT(c.cbegin());
    ASSERT_NOEXCEPT(c.cend());
    assert(c.begin() == c.end());
    assert(cc.begin() == cc.end());
    assert(c.cbegin() == c.cend());
  }
  { // N == 0
    using C = std::inplace_vector<T, 0>;
    C c;
    const C& cc = c;
    ASSERT_SAME_TYPE(typename C::iterator, decltype(c.begin()));
    ASSERT_SAME_TYPE(typename C::iterator, decltype(c.end()));
    ASSERT_SAME_TYPE(typename C::const_iterator, decltype(cc.begin()));
    ASSERT_SAME_TYPE(typename C::const_iterator, decltype(cc.end()));
    ASSERT_SAME_TYPE(typename C::const_iterator, decltype(c.cbegin()));
    ASSERT_SAME_TYPE(typename C::const_iterator, decltype(c.cend()));
    ASSERT_NOEXCEPT(c.begin());
    ASSERT_NOEXCEPT(c.end());
    ASSERT_NOEXCEPT(cc.begin());
    ASSERT_NOEXCEPT(cc.end());
    ASSERT_NOEXCEPT(c.cbegin());
    ASSERT_NOEXCEPT(c.cend());
    assert(c.begin() == c.end());
    assert(cc.begin() == cc.end());
    assert(c.cbegin() == c.cend());
    assert(c.end() - c.begin() == 0);
  }
  { // iterator arithmetic and traversal over the whole sequence, through mutable and const iterators
    using C = std::inplace_vector<T, 8>;
    C c{1, 2, 3, 4, 5};
    const C& cc = c;

    int expected = 1;
    for (auto it = c.begin(); it != c.end(); ++it)
      assert(*it == expected++);
    expected = 1;
    for (auto it = cc.begin(); it != cc.end(); ++it)
      assert(*it == expected++);

    typename C::iterator it = c.begin();
    assert(it[4] == 5);
    assert(*(it + 2) == 3);
    assert(*(2 + it) == 3);
    it += 4;
    assert(*it == 5);
    it -= 3;
    assert(*it == 2);
    assert(*it-- == 2);
    assert(*it == 1);
    assert(c.end() - c.begin() == 5);
    assert(c.begin() < c.end());

    *it = 10;
    assert(c.front() == 10);
  }
  {
    using C                      = std::inplace_vector<A, 4>;
    C c                          = {A{1, 2}};
    typename C::iterator i       = c.begin();
    i->first                     = 3;
    typename C::const_iterator j = i;
    assert(j->first == 3);
  }
  {
    using C = std::inplace_vector<T, 8>;
    C c{1, 2, 3};
    const C& cc                   = c;
    typename C::iterator i        = c.begin();
    typename C::iterator j        = c.begin();
    typename C::const_iterator ci = cc.begin();

    assert(i == ci);
    assert(ci == i);
    assert(!(i != ci));
    assert(!(ci != i));
    assert(!(i < ci));
    assert(!(ci < i));
    assert(i <= ci);
    assert(ci <= i);
    assert(!(i > ci));
    assert(!(ci > i));
    assert(i >= ci);
    assert(ci >= i);
    assert(ci - i == 0);
    assert(i - ci == 0);

    std::same_as<std::strong_ordering> decltype(auto) r1 = i <=> j;
    assert(r1 == std::strong_ordering::equal);
    std::same_as<std::strong_ordering> decltype(auto) r2 = ci <=> j;
    assert(r2 == std::strong_ordering::equal);
  }
  {
    using C = std::inplace_vector<T, 8>;
    typename C::iterator i{};
    typename C::iterator j{};
    typename C::const_iterator ci{};
    typename C::const_iterator cj{};
    assert(i == j);
    assert(ci == cj);
  }

  { // N == 1
    using C = std::inplace_vector<T, 1>;
    C c;
    assert(c.begin() == c.end());
    c.push_back(1);
    assert(c.end() - c.begin() == 1);
    assert(*c.begin() == 1);
    assert(*c.cbegin() == 1);
    assert(++c.begin() == c.end());
    assert(--c.end() == c.begin());
  }

  return true;
}

int main(int, char**) {
  test<int>();
  static_assert(test<int>());
  test<Stringy>();
  test<AllocatingType>();

  return 0;
}
