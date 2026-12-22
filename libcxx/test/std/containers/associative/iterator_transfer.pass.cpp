//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: c++03

// Iterators to elements remain usable across swap and ordinary move construction.
// An iterator incremented from the last element must reach the destination's end.

#include <cassert>
#include <map>
#include <memory>
#include <set>
#include <utility>

#include "test_macros.h"

template <class Container>
TEST_CONSTEXPR_CXX26 void test(Container first, Container second) {
  assert(first.size() == 2);
  typename Container::iterator it = first.begin();
  typename Container::const_iterator ci(it);
  auto* address = std::addressof(*it);
  first.swap(second);
  assert(it == second.begin());
  assert(ci == second.cbegin());
  assert(it.operator->() == address);
  assert(ci.operator->() == address);
  ++it;
  ++ci;
  auto* last = std::addressof(*ci);
  assert(std::addressof(*it) == last);
  Container dest(std::move(second));
  assert(std::addressof(*it) == last);
  assert(ci.operator->() == last);
  ++it;
  ++ci;
  assert(it == dest.end());
  assert(ci == dest.cend());
  --it;
  --ci;
  assert(it.operator->() == last);
  assert(std::addressof(*ci) == last);
  assert(dest.find(99) == dest.end());
  assert(dest.upper_bound(99) == dest.end());
}

TEST_CONSTEXPR_CXX26 bool test() {
  test(std::set<int>{1, 2}, std::set<int>{});
  test(std::multiset<int>{1, 1}, std::multiset<int>{9});
  test(std::map<int, int>{{1, 10}, {2, 20}}, std::map<int, int>{});
  test(std::multimap<int, int>{{1, 10}, {1, 20}}, std::multimap<int, int>{{9, 90}});
  return true;
}

int main(int, char**) {
  test();
#if TEST_STD_VER >= 26
  static_assert(test());
#endif
  return 0;
}
