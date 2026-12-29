//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// <unordered_map>

// template <class Key, class T, class Hash = hash<Key>, class Pred = equal_to<Key>,
//           class Alloc = allocator<pair<const Key, T>>>
// class unordered_map

// const_iterator find(const key_type& k) const; // constexpr since C++26

#include <unordered_map>
#include <string>
#include <cassert>
#include <iterator>

#include "constexpr_hash.h"
#include "test_macros.h"
#include "min_allocator.h"

template <template <class Key> class Hash = std::hash >
TEST_CONSTEXPR_CXX26 bool test() {
  {
    typedef std::unordered_map<int, std::string, Hash<int> > C;
    typedef std::pair<int, std::string> P;
    P a[] = {
        P(10, "ten"),
        P(20, "twenty"),
        P(30, "thirty"),
        P(40, "forty"),
        P(50, "fifty"),
        P(60, "sixty"),
        P(70, "seventy"),
        P(80, "eighty"),
    };
    const C c(std::begin(a), std::end(a));
    typename C::const_iterator i = c.find(30);
    assert(i->first == 30);
    assert(i->second == "thirty");
    i = c.find(5);
    assert(i == c.cend());
  }
#if TEST_STD_VER >= 11
  {
    typedef std::
        unordered_map<int, std::string, Hash<int>, std::equal_to<int>, min_allocator<std::pair<const int, std::string>>>
            C;
    typedef std::pair<int, std::string> P;
    P a[] = {
        P(10, "ten"),
        P(20, "twenty"),
        P(30, "thirty"),
        P(40, "forty"),
        P(50, "fifty"),
        P(60, "sixty"),
        P(70, "seventy"),
        P(80, "eighty"),
    };
    const C c(std::begin(a), std::end(a));
    typename C::const_iterator i = c.find(30);
    assert(i->first == 30);
    assert(i->second == "thirty");
    i = c.find(5);
    assert(i == c.cend());
  }
#endif

  return true;
}
int main(int, char**) {
#if _LIBCPP_STD_VER >= 26
  static_assert(test<support::constexpr_hash>());
#endif
  test();
  return 0;
}
