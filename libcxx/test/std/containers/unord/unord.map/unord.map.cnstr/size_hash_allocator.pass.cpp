//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: c++03

// <unordered_map>

// template <class Key, class T, class Hash = hash<Key>, class Pred = equal_to<Key>,
//           class Alloc = allocator<pair<const Key, T>>>
// class unordered_map

// unordered_map(size_type n, const hasher& hash, const allocator_type& alloc); // constexpr since C++26

#include <unordered_map>
#include <cassert>
#include <iterator>

#include "constexpr_hash.h"
#include "test_macros.h"
#include "../../../NotConstructible.h"
#include "../../../test_compare.h"
#include "../../../test_hash.h"
#include "test_allocator.h"
#include "min_allocator.h"

template <template <class Key> class Hash, class Allocator>
TEST_CONSTEXPR_CXX26 void test(const Allocator& alloc) {
  typedef std::unordered_map<NotConstructible,
                             NotConstructible,
                             test_hash<NotConstructible, Hash>,
                             test_equal_to<NotConstructible>,
                             Allocator >
      C;

  C c(7, test_hash<NotConstructible, Hash>(8), alloc);
  LIBCPP_ASSERT(c.bucket_count() == 7);
  assert(c.hash_function() == (test_hash<NotConstructible, Hash>(8)));
  assert(c.key_eq() == test_equal_to<NotConstructible>());
  assert(c.get_allocator() == alloc);
  assert(c.size() == 0);
  assert(c.empty());
  assert(std::distance(c.begin(), c.end()) == 0);
  assert(c.load_factor() == 0);
  assert(c.max_load_factor() == 1);
}

template <template <class Key> class Hash = std::hash >
TEST_CONSTEXPR_CXX26 bool test() {
  typedef std::pair<const NotConstructible, NotConstructible> V;

  test<Hash>(test_allocator<V>(10));
  test<Hash>(min_allocator<V>());
  test<Hash>(explicit_allocator<V>());

  return true;
}
int main(int, char**) {
#if _LIBCPP_STD_VER >= 26
  static_assert(test<support::constexpr_hash>());
#endif
  test();
  return 0;
}
