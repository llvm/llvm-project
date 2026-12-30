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

TEST(SuffixArrayTest, RepeatedSubstrings) {
  unsigned Str[] = {1, 2, 100, 1, 2, 101, 1, 2, 3, 102, 1, 2, 3, 103};
  EXPECT_EQ(find(Str, true),
            (Repeats{{3, {6, 10}}, {2, {0, 3, 6, 10}}, {2, {7, 11}}}));
  EXPECT_EQ(find(Str, false),
            (Repeats{{3, {6, 10}}, {2, {0, 3}}, {2, {7, 11}}}));
  EXPECT_TRUE(find({}, true).empty());
  EXPECT_TRUE(find({100}, true).empty());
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
