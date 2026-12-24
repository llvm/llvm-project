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

// reverse_iterator       rbegin() noexcept;
// reverse_iterator       rend() noexcept;
// const_reverse_iterator rbegin() const noexcept;
// const_reverse_iterator rend() const noexcept;
// const_reverse_iterator crbegin() const noexcept;
// const_reverse_iterator crend() const noexcept;

#include <cassert>
#include <inplace_vector>
#include <iterator>

#include "common.h"
#include "test_macros.h"

template <typename T>
constexpr bool test() {
  {
    using C = std::inplace_vector<T, 8>;
    C c;
    const C& cc = c;
    ASSERT_SAME_TYPE(typename C::reverse_iterator, decltype(c.rbegin()));
    ASSERT_SAME_TYPE(typename C::reverse_iterator, decltype(c.rend()));
    ASSERT_SAME_TYPE(typename C::const_reverse_iterator, decltype(cc.rbegin()));
    ASSERT_SAME_TYPE(typename C::const_reverse_iterator, decltype(cc.rend()));
    ASSERT_SAME_TYPE(typename C::const_reverse_iterator, decltype(c.crbegin()));
    ASSERT_SAME_TYPE(typename C::const_reverse_iterator, decltype(c.crend()));
    ASSERT_NOEXCEPT(c.rbegin());
    ASSERT_NOEXCEPT(c.rend());
    ASSERT_NOEXCEPT(cc.rbegin());
    ASSERT_NOEXCEPT(cc.rend());
    ASSERT_NOEXCEPT(c.crbegin());
    ASSERT_NOEXCEPT(c.crend());
    assert(c.rbegin() == c.rend());
    assert(c.crbegin() == c.crend());
  }
  { // N == 0
    using C = std::inplace_vector<T, 0>;
    C c;
    const C& cc = c;
    ASSERT_SAME_TYPE(typename C::reverse_iterator, decltype(c.rbegin()));
    ASSERT_SAME_TYPE(typename C::reverse_iterator, decltype(c.rend()));
    ASSERT_SAME_TYPE(typename C::const_reverse_iterator, decltype(cc.rbegin()));
    ASSERT_SAME_TYPE(typename C::const_reverse_iterator, decltype(cc.rend()));
    ASSERT_SAME_TYPE(typename C::const_reverse_iterator, decltype(c.crbegin()));
    ASSERT_SAME_TYPE(typename C::const_reverse_iterator, decltype(c.crend()));
    ASSERT_NOEXCEPT(c.rbegin());
    ASSERT_NOEXCEPT(c.rend());
    ASSERT_NOEXCEPT(cc.rbegin());
    ASSERT_NOEXCEPT(cc.rend());
    ASSERT_NOEXCEPT(c.crbegin());
    ASSERT_NOEXCEPT(c.crend());
    assert(c.rbegin() == c.rend());
    assert(cc.rbegin() == cc.rend());
    assert(c.crbegin() == c.crend());
  }
  {
    using C = std::inplace_vector<T, 8>;
    C c{1, 2, 3, 4};
    const C& cc = c;
    assert(c.rbegin() == typename C::reverse_iterator(c.end()));
    assert(c.rend() == typename C::reverse_iterator(c.begin()));
    assert(cc.rbegin() == typename C::const_reverse_iterator(cc.end()));
    assert(cc.rend() == typename C::const_reverse_iterator(cc.begin()));
    assert(c.crbegin() == typename C::const_reverse_iterator(c.cend()));
    assert(c.crend() == typename C::const_reverse_iterator(c.cbegin()));

    int expected = 4;
    for (auto it = c.crbegin(); it != c.crend(); ++it)
      assert(*it == expected--);
    assert(expected == 0);

    *c.rbegin() = 5;
    assert(c.back() == 5);
  }

  { // N == 1
    using C = std::inplace_vector<T, 1>;
    C c;
    assert(c.rbegin() == c.rend());
    c.push_back(1);
    assert(c.rend() - c.rbegin() == 1);
    assert(*c.rbegin() == 1);
    assert(*c.crbegin() == 1);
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
