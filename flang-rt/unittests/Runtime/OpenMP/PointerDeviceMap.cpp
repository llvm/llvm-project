//===-- unittests/Runtime/OpenMP/PointerDeviceMap.cpp -----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "gtest/gtest.h"
#include "flang/Runtime/OpenMP/omp_util.h"

using namespace Fortran::runtime::omp;

// The maps are static so that their storage stays reachable (PointerDeviceMap
// has no destructor, like the instance used by the allocator).

TEST(PointerDeviceMapTest, InsertAndRemove) {
  static PointerDeviceMap map;
  int a, b;
  map.insert(&a, 1);
  map.insert(&b, 2);
  EXPECT_EQ(map.removeAndGet(&b), 2);
  EXPECT_EQ(map.removeAndGet(&b), -1);
  EXPECT_EQ(map.removeAndGet(&a), 1);
  EXPECT_EQ(map.removeAndGet(&a), -1);
}

TEST(PointerDeviceMapTest, UnknownPointer) {
  static PointerDeviceMap map;
  int a;
  EXPECT_EQ(map.removeAndGet(&a), -1);
  EXPECT_EQ(map.removeAndGet(nullptr), -1);
}

TEST(PointerDeviceMapTest, GrowAndShrink) {
  static PointerDeviceMap map;
  // Use many more entries than the initial capacity, so that the map has to
  // grow several times and then shrink again as entries are removed.
  constexpr int n{5000};
  static char storage[n];
  for (int round{0}; round < 2; ++round) {
    for (int i{0}; i < n; ++i) {
      map.insert(&storage[i], i % 7);
    }
    // Remove every other entry first, then the rest in reverse order.
    for (int i{0}; i < n; i += 2) {
      EXPECT_EQ(map.removeAndGet(&storage[i]), i % 7);
    }
    for (int i{n - 1}; i >= 0; --i) {
      if (i % 2 != 0) {
        EXPECT_EQ(map.removeAndGet(&storage[i]), i % 7);
      }
    }
    EXPECT_EQ(map.removeAndGet(&storage[0]), -1);
  }
}
