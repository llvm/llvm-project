//===- IntervalMapTest.cpp ------------------------------------------------===//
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

#include "orc-rt/support/IntervalMap.h"
#include "gtest/gtest.h"

using namespace orc_rt;

TEST(IntervalMapTest, DefaultConstructed) {
  // Check that a default-constructed IntervalMap behaves as expected.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M;

  EXPECT_TRUE(M.empty());
  EXPECT_EQ(M.size(), 0U);
  EXPECT_TRUE(M.begin() == M.end());
  EXPECT_TRUE(M.find(0) == M.end());
}

TEST(IntervalMapTest, InsertSingleElement) {
  // Check that a map with a single element inserted behaves as expected.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M;

  M.insert(7, 8, 42);

  EXPECT_FALSE(M.empty());
  EXPECT_EQ(M.size(), 1U);
  EXPECT_EQ(M.find(7), M.begin());
  EXPECT_EQ(M.find(8), M.end());
  EXPECT_EQ(M.lookup(7), 42U);
  EXPECT_EQ(M.lookup(8), 0U); // 8 not present, so should return unsigned().
}

TEST(IntervalMapTest, InsertCoalesceWithPrevious) {
  // Check that insertions coalesce with previous ranges that share the same
  // value. Also check that they _don't_ coalesce if the values are different.

  // Check that insertion coalesces with previous range when values are equal.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M1;

  M1.insert(7, 8, 42);
  M1.insert(8, 9, 42);

  EXPECT_FALSE(M1.empty());
  EXPECT_EQ(M1.size(), 1U);
  EXPECT_EQ(M1.find(7), M1.find(8)); // 7 and 8 should point to same range.
  EXPECT_EQ(M1.lookup(7), 42U);      // Value should be preserved.

  // Check that insertion does not coalesce with previous range when values are
  // not equal.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M2;

  M2.insert(7, 8, 42);
  M2.insert(8, 9, 7);

  EXPECT_FALSE(M2.empty());
  EXPECT_EQ(M2.size(), 2U);
  EXPECT_NE(M2.find(7), M2.find(8)); // 7 and 8 should be different ranges.
  EXPECT_EQ(M2.lookup(7), 42U); // Keys 7 and 8 should map to different values.
  EXPECT_EQ(M2.lookup(8), 7U);
}

TEST(IntervalMapTest, InsertCoalesceWithFollowing) {
  // Check that insertions coalesce with following ranges that share the same
  // value. Also check that they _don't_ coalesce if the values are different.

  // Check that insertion coalesces with following range when values are equal.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M1;

  M1.insert(8, 9, 42);
  M1.insert(7, 8, 42);

  EXPECT_FALSE(M1.empty());
  EXPECT_EQ(M1.size(), 1U);
  EXPECT_EQ(M1.find(7), M1.find(8)); // 7 and 8 should point to same range.
  EXPECT_EQ(M1.lookup(7), 42U);      // Value should be preserved.

  // Check that insertion does not coalesce with previous range when values are
  // not equal.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M2;

  M2.insert(8, 9, 42);
  M2.insert(7, 8, 7);

  EXPECT_FALSE(M2.empty());
  EXPECT_EQ(M2.size(), 2U);
  EXPECT_EQ(M2.lookup(7), 7U); // Keys 7 and 8 should map to different values.
  EXPECT_EQ(M2.lookup(8), 42U);
}

TEST(IntervalMapTest, InsertCoalesceBoth) {
  // Check that insertions coalesce with ranges on both sides where posssible.
  // Also check that they _don't_ coalesce if the values are different.

  // Check that insertion coalesces with both previous and following ranges
  // when values are equal.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M1;

  M1.insert(7, 8, 42);
  M1.insert(9, 10, 42);

  // Check no coalescing yet.
  EXPECT_NE(M1.find(7), M1.find(9));

  // Insert a 3rd range to trigger coalescing on both sides.
  M1.insert(8, 9, 42);

  EXPECT_FALSE(M1.empty());
  EXPECT_EQ(M1.size(), 1U);
  EXPECT_EQ(M1.find(7), M1.find(8)); // 7, 8, and 9 should point to same range.
  EXPECT_EQ(M1.find(8), M1.find(9));
  EXPECT_EQ(M1.lookup(7), 42U); // Value should be preserved.

  // Check that insertion does not coalesce with previous range when values are
  // not equal.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M2;

  M2.insert(7, 8, 42);
  M2.insert(8, 9, 7);
  M2.insert(9, 10, 42);

  EXPECT_FALSE(M2.empty());
  EXPECT_EQ(M2.size(), 3U);
  EXPECT_NE(M2.find(7), M2.find(8)); // All keys should map to different ranges.
  EXPECT_NE(M2.find(8), M2.find(9));
  EXPECT_EQ(M2.lookup(7), 42U); // Key 7, 8, and 9 should map to different vals.
  EXPECT_EQ(M2.lookup(8), 7U);
  EXPECT_EQ(M2.lookup(9), 42U);
}

TEST(IntervalMapTest, EraseSingleElement) {
  // Check that we can insert and then remove a single range.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M;

  M.insert(7, 10, 42);
  EXPECT_FALSE(M.empty());
  M.erase(7, 10);
  EXPECT_TRUE(M.empty());
}

TEST(IntervalMapTest, EraseSplittingLeft) {
  // Check that removal of a trailing subrange succeeds, but leaves the
  // residual range in-place.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M;

  M.insert(7, 10, 42);
  EXPECT_FALSE(M.empty());
  M.erase(9, 10);
  EXPECT_EQ(M.size(), 1U);
  EXPECT_EQ(M.begin()->first.first, 7U);
  EXPECT_EQ(M.begin()->first.second, 9U);
}

TEST(IntervalMapTest, EraseSplittingRight) {
  // Check that removal of a leading subrange succeeds, but leaves the
  // residual range in-place.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M;

  M.insert(7, 10, 42);
  EXPECT_FALSE(M.empty());
  M.erase(7, 8);
  EXPECT_EQ(M.size(), 1U);
  EXPECT_EQ(M.begin()->first.first, 8U);
  EXPECT_EQ(M.begin()->first.second, 10U);
}

TEST(IntervalMapTest, EraseSplittingBoth) {
  // Check that removal of an interior subrange leaves both the leading and
  // trailing residual subranges in-place.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M;

  M.insert(7, 10, 42);
  EXPECT_FALSE(M.empty());
  M.erase(8, 9);
  EXPECT_EQ(M.size(), 2U);
  EXPECT_EQ(M.begin()->first.first, 7U);
  EXPECT_EQ(M.begin()->first.second, 8U);
  EXPECT_EQ(std::next(M.begin())->first.first, 9U);
  EXPECT_EQ(std::next(M.begin())->first.second, 10U);
}

TEST(IntervalMapTest, Clear) {
  // Check that clear removes all ranges.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M;

  M.insert(7, 8, 1);
  M.insert(9, 10, 2);
  EXPECT_EQ(M.size(), 2U);

  M.clear();
  EXPECT_TRUE(M.empty());
  EXPECT_EQ(M.size(), 0U);
}

TEST(IntervalMapTest, SizeNonCoalescing) {
  // Check that adjacent ranges with equal values are counted separately when
  // coalescing is disabled.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Disabled> M;

  M.insert(7, 8, 42);
  M.insert(8, 9, 42);
  EXPECT_EQ(M.size(), 2U);
}

TEST(IntervalMapTest, NonCoalescingMapPermitsNonComparableKeys) {
  // Test that values that can't be equality-compared are still usable when
  // coalescing is disabled and behave as expected.

  struct S {}; // Struct with no equality comparison.

  IntervalMap<unsigned, S, IntervalCoalescing::Disabled> M;

  M.insert(7, 8, S());

  EXPECT_FALSE(M.empty());
  EXPECT_EQ(M.size(), 1U);
  EXPECT_EQ(M.find(7), M.begin());
  EXPECT_EQ(M.find(8), M.end());
}

TEST(IntervalMapTest, OverlapsEmptyMap) {
  // Check that nothing overlaps an empty map.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M;

  EXPECT_FALSE(M.overlaps(0, 1));
  EXPECT_FALSE(M.overlaps(7, 10));
}

TEST(IntervalMapTest, OverlapsSingleRange) {
  // Check overlap queries against a map containing a single range [7, 10).
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M;

  M.insert(7, 10, 42);

  // Ranges entirely before or after don't overlap.
  EXPECT_FALSE(M.overlaps(0, 5));
  EXPECT_FALSE(M.overlaps(12, 15));

  // Ranges abutting either end don't overlap (end is exclusive).
  EXPECT_FALSE(M.overlaps(5, 7));
  EXPECT_FALSE(M.overlaps(10, 12));

  // Ranges overlapping either end overlap.
  EXPECT_TRUE(M.overlaps(5, 8));
  EXPECT_TRUE(M.overlaps(9, 12));

  // Identical, interior, and enclosing ranges overlap.
  EXPECT_TRUE(M.overlaps(7, 10));
  EXPECT_TRUE(M.overlaps(8, 9));
  EXPECT_TRUE(M.overlaps(7, 8));
  EXPECT_TRUE(M.overlaps(9, 10));
  EXPECT_TRUE(M.overlaps(5, 12));
}

TEST(IntervalMapTest, OverlapsMultipleRanges) {
  // Check overlap queries against a map with a gap: [7, 8) and [9, 10).
  // Use distinct values so the ranges don't coalesce.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M;

  M.insert(7, 8, 1);
  M.insert(9, 10, 2);

  // A range exactly filling the gap doesn't overlap.
  EXPECT_FALSE(M.overlaps(8, 9));

  // Ranges extending from the gap into either neighbor overlap.
  EXPECT_TRUE(M.overlaps(7, 9));
  EXPECT_TRUE(M.overlaps(8, 10));

  // A range spanning both neighbors overlaps.
  EXPECT_TRUE(M.overlaps(5, 12));

  // Ranges before the first and after the last don't overlap.
  EXPECT_FALSE(M.overlaps(0, 7));
  EXPECT_FALSE(M.overlaps(10, 20));
}

TEST(IntervalMapTest, OverlapsEmptyQuery) {
  // Check that an empty query range [P, P) overlaps a range [S, E) only if
  // S < P < E.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M1;

  EXPECT_FALSE(M1.overlaps(7, 7)); // Empty map: no overlap.

  M1.insert(7, 10, 42);

  EXPECT_FALSE(M1.overlaps(7, 7));   // At start: no overlap.
  EXPECT_TRUE(M1.overlaps(8, 8));    // Interior: overlap.
  EXPECT_FALSE(M1.overlaps(10, 10)); // At end: no overlap.

  // Check abutting ranges: the shared boundary is the end of one range and
  // the start of the other, so it overlaps neither.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M2;

  M2.insert(7, 8, 1);
  M2.insert(8, 9, 2);

  EXPECT_FALSE(M2.overlaps(8, 8));

  // Check that a point strictly inside a gap overlaps nothing.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M3;

  M3.insert(7, 8, 1);
  M3.insert(10, 11, 2);

  EXPECT_FALSE(M3.overlaps(9, 9));

  // Check that overlap is determined by the ranges actually in the map:
  // abutting ranges with equal values coalesce, so their former shared
  // boundary is now interior to a single range.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M4;

  M4.insert(7, 8, 1);
  M4.insert(8, 9, 1);

  EXPECT_TRUE(M4.overlaps(8, 8));
}

TEST(IntervalMapTest, ContainsEmptyMap) {
  // Check that nothing is contained in an empty map.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M;

  EXPECT_FALSE(M.contains(0, 1));
  EXPECT_FALSE(M.contains(7, 10));
}

TEST(IntervalMapTest, ContainsSingleRange) {
  // Check containment queries against a map containing a single range [7, 10).
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M;

  M.insert(7, 10, 42);

  // Identical and interior ranges are contained.
  EXPECT_TRUE(M.contains(7, 10));
  EXPECT_TRUE(M.contains(8, 9));
  EXPECT_TRUE(M.contains(7, 8));
  EXPECT_TRUE(M.contains(9, 10));

  // Ranges entirely before, after, or abutting are not contained.
  EXPECT_FALSE(M.contains(0, 5));
  EXPECT_FALSE(M.contains(12, 15));
  EXPECT_FALSE(M.contains(5, 7));
  EXPECT_FALSE(M.contains(10, 12));

  // Ranges overlapping either end, or enclosing the range, are not contained.
  EXPECT_FALSE(M.contains(5, 8));
  EXPECT_FALSE(M.contains(9, 12));
  EXPECT_FALSE(M.contains(5, 12));
}

TEST(IntervalMapTest, ContainsAcrossGap) {
  // Check that a query spanning a gap between ranges is not contained.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M;

  M.insert(7, 8, 42);
  M.insert(9, 10, 42);

  EXPECT_FALSE(M.contains(8, 9));
  EXPECT_FALSE(M.contains(7, 9));
  EXPECT_FALSE(M.contains(7, 10));
}

TEST(IntervalMapTest, ContainsAcrossAdjacentRanges) {
  // Check that a query must be contained within a single range: a query
  // spanning two abutting ranges is contained only if those ranges were
  // coalesced.

  // Coalescing map, equal values: ranges coalesce, so query is contained.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M1;

  M1.insert(7, 8, 42);
  M1.insert(8, 9, 42);

  EXPECT_TRUE(M1.contains(7, 9));

  // Coalescing map, different values: no coalescing, so not contained.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M2;

  M2.insert(7, 8, 42);
  M2.insert(8, 9, 7);

  EXPECT_TRUE(M2.contains(7, 8));
  EXPECT_TRUE(M2.contains(8, 9));
  EXPECT_FALSE(M2.contains(7, 9));

  // Non-coalescing map, equal values: no coalescing, so not contained.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Disabled> M3;

  M3.insert(7, 8, 42);
  M3.insert(8, 9, 42);

  EXPECT_TRUE(M3.contains(7, 8));
  EXPECT_TRUE(M3.contains(8, 9));
  EXPECT_FALSE(M3.contains(7, 9));
}

TEST(IntervalMapTest, ContainsEmptyQuery) {
  // Check that an empty query range [P, P) is contained in any range [S, E)
  // where S <= P <= E.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M1;

  EXPECT_FALSE(M1.contains(7, 7)); // Empty map: not contained.

  M1.insert(7, 10, 42);

  EXPECT_FALSE(M1.contains(5, 5));   // Before: not contained.
  EXPECT_TRUE(M1.contains(7, 7));    // At start: contained.
  EXPECT_TRUE(M1.contains(8, 8));    // Interior: contained.
  EXPECT_TRUE(M1.contains(10, 10));  // At end: contained.
  EXPECT_FALSE(M1.contains(11, 11)); // After: not contained.

  // Check points around a gap: [7, 8) and [10, 11).
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M2;

  M2.insert(7, 8, 1);
  M2.insert(10, 11, 2);

  EXPECT_TRUE(M2.contains(8, 8));   // End of first range: contained.
  EXPECT_FALSE(M2.contains(9, 9));  // Strictly inside the gap: not contained.
  EXPECT_TRUE(M2.contains(10, 10)); // Start of second range: contained.

  // Check that a point shared by adjacent ranges is contained.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Disabled> M3;

  M3.insert(7, 8, 1);
  M3.insert(8, 9, 1);

  EXPECT_TRUE(M3.contains(8, 8));
}

TEST(IntervalMapTest, ContainsWithNonComparableValues) {
  // Check that contains is usable when values can't be equality-compared.
  struct S {}; // Struct with no equality comparison.

  IntervalMap<unsigned, S, IntervalCoalescing::Disabled> M;

  M.insert(7, 10, S());

  EXPECT_TRUE(M.contains(8, 9));
  EXPECT_FALSE(M.contains(9, 11));
}

TEST(IntervalMapTest, InsertEmptyRange) {
  // Check that inserting an empty range is a no-op.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M1;

  M1.insert(8, 8, 42);
  EXPECT_TRUE(M1.empty());

  // Check that an empty range at the start of an existing range with a
  // different value is not stored.
  M1.insert(8, 9, 1);
  M1.insert(8, 8, 2);
  EXPECT_EQ(M1.size(), 1U);
  EXPECT_EQ(M1.lookup(8), 1U);

  // Check the same for non-coalescing maps.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Disabled> M2;

  M2.insert(8, 8, 42);
  EXPECT_TRUE(M2.empty());
}

TEST(IntervalMapTest, EraseEmptyRange) {
  // Check that erasing an empty range is a no-op, and in particular doesn't
  // split the containing range.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M;

  M.insert(7, 10, 42);
  M.erase(8, 8);
  EXPECT_EQ(M.size(), 1U);
  EXPECT_EQ(M.begin()->first.first, 7U);
  EXPECT_EQ(M.begin()->first.second, 10U);
}

TEST(IntervalMapTest, EraseBeforeFirstRange) {
  // Check that erasing a range that precedes every range in the map is a
  // no-op.
  IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled> M;

  M.insert(7, 10, 42);
  M.erase(2, 4);
  EXPECT_EQ(M.size(), 1U);
  EXPECT_EQ(M.begin()->first.first, 7U);
  EXPECT_EQ(M.begin()->first.second, 10U);
}

// The invalid-range checks are asserts, so only fire in !NDEBUG builds.
#ifndef NDEBUG
// Aliases keep template-argument commas out of EXPECT_DEATH's arguments.
using CoalescingMap =
    IntervalMap<unsigned, unsigned, IntervalCoalescing::Enabled>;
using NonCoalescingMap =
    IntervalMap<unsigned, unsigned, IntervalCoalescing::Disabled>;

TEST(IntervalMapDeathTest, InsertInvalidRange) {
  EXPECT_DEATH(CoalescingMap().insert(10, 7, 42), "Invalid range");
  EXPECT_DEATH(NonCoalescingMap().insert(10, 7, 42), "Invalid range");
}

TEST(IntervalMapDeathTest, EraseInvalidRange) {
  EXPECT_DEATH(CoalescingMap().erase(10, 7), "Invalid range");
}

TEST(IntervalMapDeathTest, ContainsInvalidRange) {
  EXPECT_DEATH(CoalescingMap().contains(10, 7), "Invalid range");
}

TEST(IntervalMapDeathTest, OverlapsInvalidRange) {
  EXPECT_DEATH(CoalescingMap().overlaps(10, 7), "Invalid range");
}
#endif // NDEBUG
