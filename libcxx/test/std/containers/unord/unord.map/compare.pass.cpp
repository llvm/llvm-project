//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// <unordered_map> // constexpr since C++26

// template <class Key, class T, class Hash = hash<Key>, class Pred = equal_to<Key>,
//           class Alloc = allocator<pair<const Key, T>>>
// class unordered_map

// https://llvm.org/PR16538
// https://llvm.org/PR16549

#include <unordered_map>
#include <cassert>

#include "constexpr_hash.h"
#include "test_macros.h"

struct Key {
  template <typename T>
  TEST_CONSTEXPR_CXX26 Key(const T&) {}
  TEST_CONSTEXPR_CXX26 bool operator==(const Key&) const { return true; }
};

template <>
struct std::hash<Key> {
  std::size_t operator()(Key const&) const { return 0; }
};
#if TEST_STD_VER >= 26
template <>
struct support::constexpr_hash<Key> {
  constexpr std::size_t operator()(Key const&) const { return 0; }
};
#endif

template <template <class Key> class Hash = std::hash >
TEST_CONSTEXPR_CXX26 bool test() {
  typedef std::unordered_map<Key, int, Hash<Key> > MapT;
  typedef typename MapT::iterator Iter;
  MapT map;
  Iter it = map.find(Key(0));
  assert(it == map.end());
  std::pair<Iter, bool> result = map.insert(std::make_pair(Key(0), 42));
  assert(result.second);
  assert(result.first->second == 42);

  return true;
}
int main(int, char**) {
#if _LIBCPP_STD_VER >= 26
  static_assert(test<support::constexpr_hash>());
#endif
  test();
  return 0;
}
