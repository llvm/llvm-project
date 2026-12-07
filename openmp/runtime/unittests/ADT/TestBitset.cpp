//===- TestBitset.cpp - Tests for the kmp_bitset functions ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "kmp_bitset.h"
#include "gtest/gtest.h"

namespace {

class kmp_bitset_test : public ::testing::Test {
protected:
  kmp_info_t *thread = nullptr;

  void SetUp() override {
    // Register the calling thread with the runtime (initializing the runtime
    // first if need be) before reading __kmp_threads.
    int gtid = __kmp_get_global_thread_id_reg();
    thread = __kmp_threads[gtid];
  }

  kmp_bitset_t *make(kmp_size_t bitsize,
                     std::initializer_list<kmp_size_t> bits = {}) {
    kmp_bitset_t *set = __kmp_bitset_alloc(thread, bitsize);
    for (kmp_size_t bit : bits)
      __kmp_bitset_set(set, bit);
    return set;
  }
};

TEST_F(kmp_bitset_test, AllocIsEmpty) {
  // Sizes either side of a chunk boundary.
  for (kmp_size_t size : {1, 63, 64, 65, 128, 200}) {
    kmp_bitset_t *set = make(size);
    EXPECT_TRUE(__kmp_bitset_empty_p(set));
    EXPECT_EQ(__kmp_bitset_popcount(set), 0);
    for (kmp_size_t bit = 0; bit < size; bit++)
      EXPECT_FALSE(__kmp_bitset_test(set, bit));
    __kmp_bitset_free(thread, set);
  }
}

TEST_F(kmp_bitset_test, SetAndTest) {
  kmp_bitset_t *set = make(130, {0, 63, 64, 129});
  for (kmp_size_t bit = 0; bit < 130; bit++)
    EXPECT_EQ(__kmp_bitset_test(set, bit),
              bit == 0 || bit == 63 || bit == 64 || bit == 129);
  EXPECT_EQ(__kmp_bitset_popcount(set), 4);
  EXPECT_FALSE(__kmp_bitset_empty_p(set));
  __kmp_bitset_free(thread, set);
}

TEST_F(kmp_bitset_test, OutOfRangeIsIgnored) {
  kmp_bitset_t *set = make(70);
  __kmp_bitset_set(set, 70);
  __kmp_bitset_set(set, 1000);
  EXPECT_TRUE(__kmp_bitset_empty_p(set));
  EXPECT_FALSE(__kmp_bitset_test(set, 70));
  EXPECT_FALSE(__kmp_bitset_test(set, 1000));
  __kmp_bitset_free(thread, set);
}

TEST_F(kmp_bitset_test, SetAllAndClearAll) {
  for (kmp_size_t size : {1, 63, 64, 65, 128, 200}) {
    kmp_bitset_t *set = make(size);
    __kmp_bitset_setall(set);
    EXPECT_EQ(__kmp_bitset_popcount(set), (kmp_int32)size);
    for (kmp_size_t bit = 0; bit < size; bit++)
      EXPECT_TRUE(__kmp_bitset_test(set, bit));
    __kmp_bitset_clearall(set);
    EXPECT_TRUE(__kmp_bitset_empty_p(set));
    __kmp_bitset_free(thread, set);
  }
}

TEST_F(kmp_bitset_test, Copy) {
  kmp_bitset_t *a = make(100, {3, 70, 99});
  kmp_bitset_t *b = make(100, {5});
  __kmp_bitset_copy(b, a);
  EXPECT_TRUE(__kmp_bitset_equal(a, b));
  EXPECT_FALSE(__kmp_bitset_test(b, 5));
  __kmp_bitset_free(thread, a);
  __kmp_bitset_free(thread, b);
}

TEST_F(kmp_bitset_test, AndOrAndNot) {
  kmp_bitset_t *b = make(100, {1, 2, 70, 80});
  kmp_bitset_t *c = make(100, {2, 3, 80, 90});
  kmp_bitset_t *a = make(100);

  __kmp_bitset_and(a, b, c);
  kmp_bitset_t *expect_and = make(100, {2, 80});
  EXPECT_TRUE(__kmp_bitset_equal(a, expect_and));

  __kmp_bitset_or(a, b, c);
  kmp_bitset_t *expect_or = make(100, {1, 2, 3, 70, 80, 90});
  EXPECT_TRUE(__kmp_bitset_equal(a, expect_or));

  __kmp_bitset_and_not(a, b, c);
  kmp_bitset_t *expect_and_not = make(100, {1, 70});
  EXPECT_TRUE(__kmp_bitset_equal(a, expect_and_not));

  for (kmp_bitset_t *set : {a, b, c, expect_and, expect_or, expect_and_not})
    __kmp_bitset_free(thread, set);
}

TEST_F(kmp_bitset_test, NullOperands) {
  kmp_bitset_t *b = make(100, {1, 70});
  kmp_bitset_t *a = make(100, {5});

  // A null operand is an empty set.
  __kmp_bitset_or(a, b, nullptr);
  EXPECT_TRUE(__kmp_bitset_equal(a, b));
  __kmp_bitset_or(a, nullptr, b);
  EXPECT_TRUE(__kmp_bitset_equal(a, b));
  __kmp_bitset_or(a, nullptr, nullptr);
  EXPECT_TRUE(__kmp_bitset_empty_p(a));
  __kmp_bitset_and_not(a, b, nullptr);
  EXPECT_TRUE(__kmp_bitset_equal(a, b));

  EXPECT_TRUE(__kmp_bitset_empty_p(nullptr));
  EXPECT_EQ(__kmp_bitset_popcount(nullptr), 0);
  EXPECT_FALSE(__kmp_bitset_test(nullptr, 0));
  EXPECT_FALSE(__kmp_bitset_intersect_p(a, nullptr));
  EXPECT_FALSE(__kmp_bitset_intersect_p(nullptr, a));
  EXPECT_TRUE(__kmp_bitset_subset_p(a, nullptr));
  EXPECT_FALSE(__kmp_bitset_equal(a, nullptr));
  __kmp_bitset_clearall(a);
  EXPECT_TRUE(__kmp_bitset_equal(a, nullptr));
  __kmp_bitset_clearall(nullptr);

  __kmp_bitset_free(thread, a);
  __kmp_bitset_free(thread, b);
}

TEST_F(kmp_bitset_test, SubsetAndIntersect) {
  kmp_bitset_t *a = make(100, {1, 2, 70});
  kmp_bitset_t *sub = make(100, {1, 70});
  kmp_bitset_t *other = make(100, {3, 71});
  kmp_bitset_t *empty = make(100);

  EXPECT_TRUE(__kmp_bitset_subset_p(a, sub));
  EXPECT_FALSE(__kmp_bitset_subset_p(sub, a));
  EXPECT_TRUE(__kmp_bitset_subset_p(a, a));
  EXPECT_TRUE(__kmp_bitset_subset_p(a, empty));
  EXPECT_FALSE(__kmp_bitset_subset_p(a, other));

  EXPECT_TRUE(__kmp_bitset_intersect_p(a, sub));
  EXPECT_FALSE(__kmp_bitset_intersect_p(a, other));
  EXPECT_FALSE(__kmp_bitset_intersect_p(a, empty));

  for (kmp_bitset_t *set : {a, sub, other, empty})
    __kmp_bitset_free(thread, set);
}

TEST_F(kmp_bitset_test, DifferentSizes) {
  // Comparisons treat the missing chunks of the shorter set as zero.
  kmp_bitset_t *small = make(10, {1, 9});
  kmp_bitset_t *big = make(200, {1, 9});
  EXPECT_TRUE(__kmp_bitset_equal(small, big));
  EXPECT_TRUE(__kmp_bitset_equal(big, small));
  EXPECT_TRUE(__kmp_bitset_subset_p(small, big));
  EXPECT_TRUE(__kmp_bitset_intersect_p(small, big));
  __kmp_bitset_set(big, 150);
  EXPECT_FALSE(__kmp_bitset_equal(small, big));
  EXPECT_FALSE(__kmp_bitset_subset_p(small, big));
  EXPECT_TRUE(__kmp_bitset_subset_p(big, small));
  __kmp_bitset_free(thread, small);
  __kmp_bitset_free(thread, big);
}

TEST_F(kmp_bitset_test, Signature) {
  kmp_bitset_t *a = make(200, {1, 70, 150});
  kmp_bitset_t *b = make(200, {1, 70, 150});
  // Equal sets have equal signatures, whatever their sizes.
  kmp_bitset_t *c = make(400, {1, 70, 150});
  EXPECT_EQ(__kmp_bitset_signature(a), __kmp_bitset_signature(b));
  EXPECT_EQ(__kmp_bitset_signature(a), __kmp_bitset_signature(c));

  // The same word in a different chunk is a different set.
  kmp_bitset_t *low = make(200, {3});
  kmp_bitset_t *high = make(200, {67});
  EXPECT_NE(__kmp_bitset_signature(low), __kmp_bitset_signature(high));

  kmp_bitset_t *empty = make(200);
  EXPECT_EQ(__kmp_bitset_signature(empty), 0u);

  for (kmp_bitset_t *set : {a, b, c, low, high, empty})
    __kmp_bitset_free(thread, set);
}

} // namespace
