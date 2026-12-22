//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: can-test-hardening-assertions-fast
// REQUIRES: libcpp-has-abi-checked-tree-iterators
// UNSUPPORTED: c++03

#include <functional>
#include <map>
#include <set>
#include <utility>

#include "check_assertion.h"
#include "min_allocator.h"

template <class C>
void check(C c) {
  [[maybe_unused]] const char* message = "Cannot dereference a non-dereferenceable ordered container iterator";
  typename C::iterator i               = c.end();
  typename C::const_iterator ci        = c.cend();
  TEST_LIBCPP_ASSERT_FAILURE(*i, message);
  TEST_LIBCPP_ASSERT_FAILURE(*ci, message);
  TEST_LIBCPP_ASSERT_FAILURE(i.operator->(), message);
  TEST_LIBCPP_ASSERT_FAILURE(ci.operator->(), message);
  typename C::iterator singular{};
  typename C::const_iterator const_singular{};
  TEST_LIBCPP_ASSERT_FAILURE(*singular, message);
  TEST_LIBCPP_ASSERT_FAILURE(*const_singular, message);
  TEST_LIBCPP_ASSERT_FAILURE(singular.operator->(), message);
  TEST_LIBCPP_ASSERT_FAILURE(const_singular.operator->(), message);
}

int main(int, char**) {
  check(std::map<int, int>{{1, 1}});
  check(std::multimap<int, int>{{1, 1}});
  check(std::set<int>{1});
  check(std::multiset<int>{1});
  check(std::map<int, int, std::less<int>, min_allocator<std::pair<const int, int>>>{{1, 1}});
  check(std::set<int, std::less<int>, min_allocator<int>>{1});
  check(std::map<int, int>{});
  check(std::multimap<int, int>{});
  check(std::set<int>{});
  check(std::multiset<int>{});
  return 0;
}
