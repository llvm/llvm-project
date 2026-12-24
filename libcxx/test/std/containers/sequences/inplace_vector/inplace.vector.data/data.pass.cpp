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

// constexpr T* data() noexcept;
// constexpr const T* data() const noexcept;

#include <cassert>
#include <cstddef>
#include <inplace_vector>
#include <memory>
#include <utility>

#include "test_macros.h"
#include "../common.h"

struct Nasty {
  // make sure we're not using this operator&
  Nasty* operator&() const {
    assert(false);
    return nullptr;
  }
  int i_;
};

template <typename T>
constexpr bool test() {
  {
    std::inplace_vector<T, 4> c{1, 2, 3};
    ASSERT_NOEXCEPT(c.data());
    ASSERT_SAME_TYPE(decltype(c.data()), T*);
    ASSERT_SAME_TYPE(decltype(std::as_const(c).data()), const T*);

    assert(c.data() == &c.front());
    assert(std::as_const(c).data() == &c.front());
    assert(std::as_const(c).data() == &std::as_const(c).front());

    c.data()[1] = 5;
    assert(c[1] == 5);
    assert(std::as_const(c)[1] == 5);
    c.push_back(6);
    assert(c.data()[3] == 6);
    assert(std::as_const(c).data()[3] == 6);
  }

  {
    const std::inplace_vector<T, 100> v(100);
    assert(v.data() == std::addressof(v.front()));
  }

  {
    const std::inplace_vector<Nasty, 100> v(100);
    assert(v.data() == std::addressof(v.front()));
  }

  { // [inplace.vector.data]/1: [data(), data() + size()) is a valid range
    std::inplace_vector<T, 4> c{1, 2, 3};
    for (std::size_t i = 0; i != c.size(); ++i)
      assert(c.data() + i == std::addressof(c[i]));
    assert(c.data() + c.size() == std::to_address(c.end()));
    c.clear();
    assert(c.data() == std::to_address(c.begin()));
  }

  {
    const std::inplace_vector<T, 4> v;
    ASSERT_SAME_TYPE(decltype(v.data()), const T*);
    ASSERT_NOEXCEPT(v.data());
    assert(v.data() == v.data());
  }

  {
    std::inplace_vector<T, 0> empty;
    assert(empty.data() == empty.data());
    assert(std::as_const(empty).data() == std::as_const(empty).data());
    assert(empty.data() == nullptr);
  }

  { // N == 1
    std::inplace_vector<T, 1> c{1};
    assert(c.data() == std::addressof(c.front()));
    assert(std::as_const(c).data() == std::addressof(c.front()));
    assert(*c.data() == 1);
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
