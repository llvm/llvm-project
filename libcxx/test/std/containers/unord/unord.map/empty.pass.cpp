//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// <unordered_map>

// class unordered_map

// bool empty() const noexcept; // constexpr since C++26

#include <unordered_map>
#include <cassert>

#include "constexpr_hash.h"
#include "test_macros.h"
#include "min_allocator.h"

template <template <class Key> class Hash = std::hash >
TEST_CONSTEXPR_CXX26 bool test() {
  {
    typedef std::unordered_map<int, double, Hash<int> > M;
    M m;
    ASSERT_NOEXCEPT(m.empty());
    assert(m.empty());
    m.insert(typename M::value_type(1, 1.5));
    assert(!m.empty());
    m.clear();
    assert(m.empty());
  }
#if TEST_STD_VER >= 11
  {
    typedef std::unordered_map<int, double, Hash<int>, std::equal_to<int>, min_allocator<std::pair<const int, double>>>
        M;
    M m;
    ASSERT_NOEXCEPT(m.empty());
    assert(m.empty());
    m.insert(typename M::value_type(1, 1.5));
    assert(!m.empty());
    m.clear();
    assert(m.empty());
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
