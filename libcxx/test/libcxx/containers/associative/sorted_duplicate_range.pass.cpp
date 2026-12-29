//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: c++03

// Constructing a unique-key container from a sorted range with adjacent
// equivalent keys should not search the tree again for each duplicate.

#include <cassert>
#include <map>
#include <set>
#include <utility>

#include "test_macros.h"

struct CountingLess {
  int* comparisons;
  int divisor;

  TEST_CONSTEXPR_CXX26 bool operator()(int lhs, int rhs) const {
    ++*comparisons;
    return lhs / divisor < rhs / divisor;
  }
};

template <class Input, int NumKeys>
TEST_CONSTEXPR_CXX26 void test_set(int divisor) {
  Input input[2 * NumKeys] = {};
  for (int i = 0; i != 2 * NumKeys; ++i)
    input[i] = static_cast<Input>(divisor == 1 ? i / 2 : i);

  int comparisons = 0;
  std::set<int, CountingLess> container(input, input + 2 * NumKeys, CountingLess{&comparisons, divisor});
  // Leave room for different constant factors while rejecting a root search
  // for every duplicate as the sorted range grows.
  assert(comparisons <= 4 * (2 * NumKeys));
  assert(container.size() == NumKeys);
  int expected = 0;
  for (int key : container) {
    assert(key / divisor == expected);
    ++expected;
  }
}

template <class Input, int NumKeys>
TEST_CONSTEXPR_CXX26 void test_map(int divisor) {
  std::pair<Input, int> input[2 * NumKeys] = {};
  for (int i = 0; i != 2 * NumKeys; ++i)
    input[i] = std::pair<Input, int>(static_cast<Input>(divisor == 1 ? i / 2 : i), i);

  int comparisons = 0;
  std::map<int, int, CountingLess> container(input, input + 2 * NumKeys, CountingLess{&comparisons, divisor});
  assert(comparisons <= 4 * (2 * NumKeys));
  assert(container.size() == NumKeys);
  int expected = 0;
  for (const auto& entry : container) {
    assert(entry.first / divisor == expected);
    ++expected;
  }
}

template <int NumKeys>
TEST_CONSTEXPR_CXX26 bool test() {
  for (int divisor = 1; divisor != 3; ++divisor) {
    // int keys are extracted directly; short keys require constructing a node
    // before the key can be examined. Cover both paths for set and map.
    test_set<int, NumKeys>(divisor);
    test_set<short, NumKeys>(divisor);
    test_map<int, NumKeys>(divisor);
    test_map<short, NumKeys>(divisor);
  }
  return true;
}

int main(int, char**) {
  test<32>();
  test<128>();
#if TEST_STD_VER >= 26
  static_assert(test<16>());
#endif
  return 0;
}
