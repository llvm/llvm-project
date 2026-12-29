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

// hasher key_eq() const; // constexpr since C++26

#include <unordered_map>
#include <string>
#include <cassert>

#include "constexpr_hash.h"
#include "test_macros.h"

template <template <class Key> class Hash = std::hash >
TEST_CONSTEXPR_CXX26 bool test() {
  typedef std::unordered_map<int, std::string, Hash<int> > map_type;

  map_type m;
  std::pair<typename map_type::iterator, bool> p1 = m.insert(typename map_type::value_type(1, "abc"));
  std::pair<typename map_type::iterator, bool> p2 = m.insert(typename map_type::value_type(2, "abc"));

  const map_type& cm = m;

  assert(cm.key_eq()(p1.first->first, p1.first->first));
  assert(cm.key_eq()(p2.first->first, p2.first->first));
  assert(!cm.key_eq()(p1.first->first, p2.first->first));
  assert(!cm.key_eq()(p2.first->first, p1.first->first));

  return true;
}
int main(int, char**) {
#if _LIBCPP_STD_VER >= 26
  static_assert(test<support::constexpr_hash>());
#endif
  test();
  return 0;
}
