//===- IntervalSetTest.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file is a part of the ORC runtime.
//
//===----------------------------------------------------------------------===//

#include "orc-rt/support/IntervalSet.h"
#include "gtest/gtest.h"

using namespace orc_rt;

TEST(IntervalSetTest, DefaultConstructed) {
  // Check that a default-constructed IntervalSet behaves as expected.
  IntervalSet<unsigned, IntervalCoalescing::Enabled> S;

  EXPECT_TRUE(S.empty());
  EXPECT_EQ(S.size(), 0U);
  EXPECT_TRUE(S.begin() == S.end());
  EXPECT_TRUE(S.find(0) == S.end());
}

TEST(IntervalSetTest, InsertSingleElement) {
  // Check that a set with a single element inserted behaves as expected.
  IntervalSet<unsigned, IntervalCoalescing::Enabled> S;

  S.insert(7, 8);

  EXPECT_FALSE(S.empty());
  EXPECT_EQ(S.size(), 1U);
  EXPECT_EQ(S.find(7), S.begin());
  EXPECT_EQ(S.find(8), S.end());
}

TEST(IntervalSetTest, InsertCoalesceWithPrevious) {
  // Check that insertions coalesce with previous ranges.
  IntervalSet<unsigned, IntervalCoalescing::Enabled> S;

  S.insert(7, 8);
  S.insert(8, 9);

  EXPECT_FALSE(S.empty());
  EXPECT_EQ(S.size(), 1U);
  EXPECT_EQ(S.find(7), S.find(8)); // 7 and 8 should point to same range.
}

TEST(IntervalSetTest, InsertCoalesceWithFollowing) {
  // Check that insertions coalesce with following ranges.
  IntervalSet<unsigned, IntervalCoalescing::Enabled> S;

  S.insert(8, 9);
  S.insert(7, 8);

  EXPECT_FALSE(S.empty());
  EXPECT_EQ(S.size(), 1U);
  EXPECT_EQ(S.find(7), S.find(8)); // 7 and 8 should point to same range.
}

TEST(IntervalSetTest, InsertCoalesceBoth) {
  // Check that insertions coalesce with ranges on both sides.
  IntervalSet<unsigned, IntervalCoalescing::Enabled> S;

  S.insert(7, 8);
  S.insert(9, 10);

  // Check no coalescing yet.
  EXPECT_NE(S.find(7), S.find(9));

  // Insert a 3rd range to trigger coalescing on both sides.
  S.insert(8, 9);

  EXPECT_FALSE(S.empty());
  EXPECT_EQ(S.size(), 1U);
  EXPECT_EQ(S.find(7), S.find(8)); // 7, 8, and 9 should point to same range.
  EXPECT_EQ(S.find(8), S.find(9));
}

TEST(IntervalSetTest, EraseSplittingLeft) {
  // Check that removal of a trailing subrange succeeds, but leaves the
  // residual range in-place.
  IntervalSet<unsigned, IntervalCoalescing::Enabled> S;

  S.insert(7, 10);
  EXPECT_FALSE(S.empty());
  S.erase(9, 10);
  EXPECT_EQ(S.size(), 1U);
  EXPECT_EQ(S.begin()->first, 7U);
  EXPECT_EQ(S.begin()->second, 9U);
}

TEST(IntervalSetTest, EraseSplittingRight) {
  // Check that removal of a leading subrange succeeds, but leaves the
  // residual range in-place.
  IntervalSet<unsigned, IntervalCoalescing::Enabled> S;

  S.insert(7, 10);
  EXPECT_FALSE(S.empty());
  S.erase(7, 8);
  EXPECT_EQ(S.size(), 1U);
  EXPECT_EQ(S.begin()->first, 8U);
  EXPECT_EQ(S.begin()->second, 10U);
}

TEST(IntervalSetTest, EraseSplittingBoth) {
  // Check that removal of an interior subrange leaves both the leading and
  // trailing residual subranges in-place.
  IntervalSet<unsigned, IntervalCoalescing::Enabled> S;

  S.insert(7, 10);
  EXPECT_FALSE(S.empty());
  S.erase(8, 9);
  EXPECT_EQ(S.size(), 2U);
  EXPECT_EQ(S.begin()->first, 7U);
  EXPECT_EQ(S.begin()->second, 8U);
  EXPECT_EQ(std::next(S.begin())->first, 9U);
  EXPECT_EQ(std::next(S.begin())->second, 10U);
}

TEST(IntervalSetTest, Clear) {
  // Check that clear removes all ranges.
  IntervalSet<unsigned, IntervalCoalescing::Enabled> S;

  S.insert(7, 8);
  S.insert(9, 10);
  EXPECT_EQ(S.size(), 2U);

  S.clear();
  EXPECT_TRUE(S.empty());
  EXPECT_EQ(S.size(), 0U);
}

TEST(IntervalSetTest, Overlaps) {
  // Check that overlaps forwards to the underlying map. Edge cases are
  // covered by the IntervalMap::overlaps tests.
  IntervalSet<unsigned, IntervalCoalescing::Enabled> S;

  EXPECT_FALSE(S.overlaps(7, 10));

  S.insert(7, 10);

  EXPECT_TRUE(S.overlaps(8, 9));
  EXPECT_FALSE(S.overlaps(5, 7));
  EXPECT_FALSE(S.overlaps(10, 12));
}

TEST(IntervalSetTest, Contains) {
  // Check that contains forwards to the underlying map. Edge cases are
  // covered by the IntervalMap::contains tests.
  IntervalSet<unsigned, IntervalCoalescing::Enabled> S;

  EXPECT_FALSE(S.contains(7, 10));

  S.insert(7, 10);

  EXPECT_TRUE(S.contains(8, 9));
  EXPECT_FALSE(S.contains(5, 8));
  EXPECT_FALSE(S.contains(9, 12));
}

TEST(IntervalSetTest, ContainsAcrossAdjacentRanges) {
  // Check that a query spanning two abutting ranges is contained only if the
  // ranges were coalesced.
  IntervalSet<unsigned, IntervalCoalescing::Enabled> S1;

  S1.insert(7, 8);
  S1.insert(8, 9);

  EXPECT_TRUE(S1.contains(7, 9));

  IntervalSet<unsigned, IntervalCoalescing::Disabled> S2;

  S2.insert(7, 8);
  S2.insert(8, 9);

  EXPECT_TRUE(S2.contains(7, 8));
  EXPECT_TRUE(S2.contains(8, 9));
  EXPECT_FALSE(S2.contains(7, 9));
}
