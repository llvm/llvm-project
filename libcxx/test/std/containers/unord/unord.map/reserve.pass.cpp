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

// void reserve(size_type n); // constexpr since C++26

#include <unordered_map>
#include <string>
#include <cassert>

#include "constexpr_hash.h"
#include "test_macros.h"
#include "min_allocator.h"

template <class C>
TEST_CONSTEXPR_CXX26 void test(const C& c) {
  assert(c.size() == 4);
  assert(c.at(1) == "one");
  assert(c.at(2) == "two");
  assert(c.at(3) == "three");
  assert(c.at(4) == "four");
}

template <template <class Key> class Hash = std::hash >
TEST_CONSTEXPR_CXX26 void reserve_invariant(std::size_t n) // LWG #2156
{
  for (std::size_t i = 0; i < n; ++i) {
    std::unordered_map<std::size_t, size_t, Hash<std::size_t> > c;
    c.reserve(n);
    std::size_t buckets = c.bucket_count();
    for (std::size_t j = 0; j < i; ++j) {
      c[i] = i;
      assert(buckets == c.bucket_count());
    }
  }
}

template <template <class Key> class Hash = std::hash >
TEST_CONSTEXPR_CXX26 bool test() {
  {
    typedef std::unordered_map<int, std::string, Hash<int> > C;
    typedef std::pair<int, std::string> P;
    P a[] = {
        P(1, "one"),
        P(2, "two"),
        P(3, "three"),
        P(4, "four"),
        P(1, "four"),
        P(2, "four"),
    };
    C c(a, a + sizeof(a) / sizeof(a[0]));
    test(c);
    assert(c.bucket_count() >= 5);
    c.reserve(3);
    LIBCPP_ASSERT(c.bucket_count() == 5);
    test(c);
    c.max_load_factor(2);
    c.reserve(3);
    assert(c.bucket_count() >= 2);
    test(c);
    c.reserve(31);
    assert(c.bucket_count() >= 16);
    test(c);
  }
#if TEST_STD_VER >= 11
  {
    typedef std::
        unordered_map<int, std::string, Hash<int>, std::equal_to<int>, min_allocator<std::pair<const int, std::string>>>
            C;
    typedef std::pair<int, std::string> P;
    P a[] = {
        P(1, "one"),
        P(2, "two"),
        P(3, "three"),
        P(4, "four"),
        P(1, "four"),
        P(2, "four"),
    };
    C c(a, a + sizeof(a) / sizeof(a[0]));
    test(c);
    assert(c.bucket_count() >= 5);
    c.reserve(3);
    LIBCPP_ASSERT(c.bucket_count() == 5);
    test(c);
    c.max_load_factor(2);
    c.reserve(3);
    assert(c.bucket_count() >= 2);
    test(c);
    c.reserve(31);
    assert(c.bucket_count() >= 16);
    test(c);
  }
#endif
  reserve_invariant<Hash>(20);

  return true;
}
int main(int, char**) {
#if _LIBCPP_STD_VER >= 26
  static_assert(test<support::constexpr_hash>());
#endif
  test();
  return 0;
}
