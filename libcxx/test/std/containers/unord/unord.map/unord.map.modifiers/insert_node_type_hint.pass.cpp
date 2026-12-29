//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: c++03, c++11, c++14

// <unordered_map>

// class unordered_map

// iterator insert(const_iterator hint, node_type&&); // constexpr since C++26

#include <unordered_map>

#include "constexpr_hash.h"
#include "test_macros.h"
#include "min_allocator.h"

template <class Container>
TEST_CONSTEXPR_CXX26 typename Container::node_type
node_factory(Container& c, typename Container::key_type const& key, typename Container::mapped_type const& mapped) {
  auto p = c.insert({key, mapped});
  assert(p.second);
  return c.extract(p.first);
}

template <class Container>
TEST_CONSTEXPR_CXX26 void test(Container& c) {
  auto* nf = &node_factory<Container>;

  Container c2;

  for (int i = 0; i != 10; ++i) {
    typename Container::node_type node = nf(c2, i, i + 1);
    assert(!node.empty());
    std::size_t prev = c.size();
    auto it          = c.insert(c.end(), std::move(node));
    assert(node.empty());
    assert(prev + 1 == c.size());
    assert(it->first == i);
    assert(it->second == i + 1);
  }

  assert(c.size() == 10);

  for (int i = 0; i != 10; ++i) {
    assert(c.count(i) == 1);
    assert(c[i] == i + 1);
  }
}

template <template <class Key> class Hash = std::hash >
TEST_CONSTEXPR_CXX26 bool test() {
  std::unordered_map<int, int, Hash<int> > m;
  test(m);
  std::unordered_map<int, int, Hash<int>, std::equal_to<int>, min_allocator<std::pair<const int, int>>> m2;
  test(m2);

  return true;
}
int main(int, char**) {
#if _LIBCPP_STD_VER >= 26
  static_assert(test<support::constexpr_hash>());
#endif
  test();
  return 0;
}
