//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// <unordered_map>

// class unordered_map

// allocator_type get_allocator() const // constexpr since C++26

#include <unordered_map>
#include <cassert>
#include <string>

#include "test_allocator.h"
#include "test_macros.h"

TEST_CONSTEXPR_CXX26 bool test() {
  typedef std::pair<const int, std::string> ValueType;
  {
    std::allocator<ValueType> alloc;
    const std::unordered_map<int, std::string> m(alloc);
    assert(m.get_allocator() == alloc);
  }
  {
    other_allocator<ValueType> alloc(1);
    const std::unordered_map<int, std::string, std::hash<int>, std::equal_to<int>, other_allocator<ValueType> > m(
        alloc);
    assert(m.get_allocator() == alloc);
  }

  return true;
}
int main(int, char**) {
#if _LIBCPP_STD_VER >= 26
  static_assert(test());
#endif
  test();
  return 0;
}
