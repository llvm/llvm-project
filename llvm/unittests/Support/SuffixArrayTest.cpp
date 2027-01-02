//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Support/SuffixArray.h"
#include "llvm/ADT/STLExtras.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include <map>
#include <random>

using namespace llvm;

namespace {

using Repeats = std::vector<std::pair<unsigned, std::vector<unsigned>>>;

constexpr unsigned Boundary = 100;

Repeats find(ArrayRef<unsigned> Str, bool AllOccurrences) {
  Repeats Res;
  forEachRepeatedSubstring(Str, Boundary, AllOccurrences,
                           [&](unsigned Len, ArrayRef<unsigned> Starts) {
                             Res.emplace_back(Len, Starts.vec());
                           });
  return Res;
}

Repeats findNaive(ArrayRef<unsigned> Str, bool AllOccurrences) {
  std::map<std::vector<unsigned>, std::vector<unsigned>> Occurrences;
  for (unsigned I = 0; I != Str.size(); ++I)
    for (unsigned Len = 1; I + Len <= Str.size(); ++Len)
      Occurrences[Str.slice(I, Len).vec()].push_back(I);
  Repeats Res;
  for (auto &[Sub, Starts] : Occurrences) {
    unsigned Len = Sub.size();
    if (Len < 2 || Starts.size() < 2)
      continue;
    auto Extended = [&](unsigned I) {
      return Occurrences[Str.slice(I, Len + 1).vec()].size();
    };
    if (Extended(Starts[0]) == Starts.size())
      continue;
    if (!AllOccurrences)
      erase_if(Starts, [&](unsigned I) { return Extended(I) > 1; });
    if (Starts.size() > 1)
      Res.emplace_back(Len, Starts);
  }
  return Res;
}

void checkAgainstNaive(ArrayRef<unsigned> Str) {
  for (bool AllOccurrences : {false, true}) {
    auto Expected = findNaive(Str, AllOccurrences);
    EXPECT_THAT(find(Str, AllOccurrences),
                testing::UnorderedElementsAreArray(Expected));
  }
}

TEST(SuffixArrayTest, RepeatedSubstrings) {
  unsigned Str[] = {1, 2, 100, 1, 2, 101, 1, 2, 3, 102, 1, 2, 3, 103};
  EXPECT_EQ(find(Str, true),
            (Repeats{{3, {6, 10}}, {2, {0, 3, 6, 10}}, {2, {7, 11}}}));
  EXPECT_EQ(find(Str, false),
            (Repeats{{3, {6, 10}}, {2, {0, 3}}, {2, {7, 11}}}));
  EXPECT_TRUE(find({}, true).empty());
  EXPECT_TRUE(find({100}, true).empty());
}

TEST(SuffixArrayTest, NestedRanges) {
  // The starts of 111 appear as {1, 0} in SA and are sorted before we
  // visit the enclosing range for 11.
  unsigned Str[] = {1, 1, 1, 1, 0, 1, 1, Boundary};
  EXPECT_EQ(find(Str, true), (Repeats{{3, {0, 1}}, {2, {0, 1, 2, 5}}}));
  EXPECT_EQ(find(Str, false), (Repeats{{3, {0, 1}}, {2, {2, 5}}}));
}

TEST(SuffixArrayTest, DistinctLMSSubstrings) {
  // The LMS suffixes at 1, 3 and 5 have distinct ranks in reverse order.
  // A final induction is still needed to order suffixes 0 and 2.
  unsigned Str[] = {2, 1, 2, 1, 2, 0, Boundary};
  for (bool AllOccurrences : {false, true})
    EXPECT_EQ(find(Str, AllOccurrences), (Repeats{{2, {1, 3}}, {3, {0, 2}}}));
}

TEST(SuffixArrayTest, MixedTypesInBucket) {
  // The bucket for 1 contains the L-type suffix at 0 and the LMS suffixes
  // at 3 and 5. Filling the bucket from the end must preserve their order.
  unsigned Str[] = {1, 0, 2, 1, 2, 1, 2, Boundary};
  for (bool AllOccurrences : {false, true})
    EXPECT_EQ(find(Str, AllOccurrences), (Repeats{{2, {3, 5}}, {3, {2, 4}}}));
}

TEST(SuffixArrayTest, NestedRecursion) {
  // The reduced string 1 0 1 0 2 1 0 1 0 3 has equal LMS substrings
  // at 1 and 6. Their order matters for the repeat at 0 and 10.
  checkAgainstNaive(
      {2, 1, 2, 0, 2, 1, 2, 0, 2, 1, 2, 1, 2, 0, 2, 1, 2, 0, 2, 1, Boundary});
}

TEST(SuffixArrayTest, ConsecutiveBoundaries) {
  // Adjacent boundaries must stay in their assigned slots during induction.
  // Their original numbers need not be in ascending order.
  unsigned Str[] = {1, 2, -3u, -4u, 1, 2, -5u, 1, 2, -6u};
  for (bool AllOccurrences : {false, true}) {
    EXPECT_EQ(find(Str, AllOccurrences), (Repeats{{2, {0, 4, 7}}}));
    EXPECT_TRUE(find({-3u, -4u, -5u}, AllOccurrences).empty());
  }
}

TEST(SuffixArrayTest, EqualRunsAfterBoundaries) {
  // The runs of 1 followed by 2 are S-type even though they follow
  // boundaries and are not LMS. The run followed by 0 is L-type.
  checkAgainstNaive({-1u, 1, 1, 1, 2, 100, 1, 1, 0, -2u, 1, 1, 2, 101});
}

TEST(SuffixArrayTest, BoundariesAcrossRecursion) {
  // The LMS substrings at 4 and 6 require recursion. The S-type suffixes
  // at 1 and 11 follow boundaries and are induced in the backward pass.
  checkAgainstNaive({100, 1, 101, 2, 0, 2, 0, 2, 0, 2, 102, 1, 103});
}

TEST(SuffixArrayTest, RecursiveInputFillsOrdinarySA) {
  // Three L/S pairs leave exactly enough room for the reduced string
  // and its suffix array before the boundary.
  checkAgainstNaive({1, 0, 1, 0, 1, 0, Boundary});
}

TEST(SuffixArrayTest, Random) {
  std::mt19937 Rng(0);
  for (unsigned Iter = 0; Iter != 500; ++Iter) {
    unsigned NumSymbols = 1 + Rng() % 3, Unique = Boundary;
    std::vector<unsigned> Str(Rng() % (Iter / 12 + 1));
    for (unsigned &C : Str)
      C = Rng() % 16 ? Rng() % NumSymbols : Unique++;
    Str.push_back(Unique);
    for (bool AllOccurrences : {false, true})
      ASSERT_THAT(
          find(Str, AllOccurrences),
          testing::UnorderedElementsAreArray(findNaive(Str, AllOccurrences)))
          << testing::PrintToString(Str);
  }
}

} // namespace
