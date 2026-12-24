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

// constexpr ~inplace_vector();

#include <cassert>
#include <inplace_vector>
#include <type_traits>

#include "../common.h"
#include "test_macros.h"

struct NonTrivialDtor {
  ~NonTrivialDtor() {}
};

static_assert(std::is_nothrow_destructible_v<std::inplace_vector<int, 0> >);
static_assert(std::is_nothrow_destructible_v<std::inplace_vector<int, 8> >);
static_assert(std::is_nothrow_destructible_v<std::inplace_vector<NonTrivialDtor, 0> >);
static_assert(std::is_nothrow_destructible_v<std::inplace_vector<NonTrivialDtor, 8> >);

constexpr bool test() {
  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    int alive = 0;
    {
      [[maybe_unused]] std::inplace_vector<AliveTracker, 0> c;
    }
    assert(alive == 0);
    {
      [[maybe_unused]] std::inplace_vector<AliveTracker, 4> c;
    }
    assert(alive == 0);
    { // N == 1
      std::inplace_vector<AliveTracker, 1> c;
      c.emplace_back(alive, 1);
      assert(alive == 1);
    }
    assert(alive == 0);
    { // partially filled
      std::inplace_vector<AliveTracker, 4> c;
      c.emplace_back(alive, 1);
      c.emplace_back(alive, 2);
      assert(alive == 2);
    }
    assert(alive == 0);
    { // full
      std::inplace_vector<AliveTracker, 4> c;
      for (int i = 0; i != 4; ++i)
        c.emplace_back(alive, i);
      assert(alive == 4);
    }
    assert(alive == 0);
  }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
