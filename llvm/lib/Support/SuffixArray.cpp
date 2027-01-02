//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Support/SuffixArray.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include <numeric>
#include <vector>

using namespace llvm;

// Return the start indices of the suffixes of S in lexicographical order. The
// symbols are in [0, NumSymbols). S is overwritten, so callers move it in.
//
// This is SA-IS (Nong, Zhang and Chan, "Two Efficient Algorithms for Linear
// Time Suffix Array Construction"). A suffix is S-type if it is less than the
// one to its right. Otherwise, or if it is the last one, it is L-type. An
// S-type suffix to the right of an L-type one is LMS.
static std::vector<unsigned> buildSuffixArray(std::vector<unsigned> S,
                                              unsigned NumSymbols) {
  unsigned N = S.size();

  // Replace each symbol C with 2 * C + IsSType. Among the suffixes that start
  // with C, the L-type ones are less than the S-type ones.
  std::vector<unsigned> Bucket(2 * NumSymbols + 1);
  for (unsigned I = N, Next = 0; I--; Next = S[I]) {
    S[I] = 2 * S[I] + (2 * S[I] < Next);
    ++Bucket[S[I] + 1];
  }
  std::partial_sum(Bucket.begin(), Bucket.end(), Bucket.begin());
  auto IsLMS = [&](unsigned I) { return I && S[I - 1] % 2 < S[I] % 2; };
  std::vector<unsigned> LMS;
  copy_if(seq(N), std::back_inserter(LMS), IsLMS);

  // Sort all suffixes, given the order of the LMS ones. Suffixes with the same
  // first symbol are ordered like the ones to their right. Reaching a suffix
  // places the one to its left: L-type ones in ascending order, then S-type
  // ones, including LMS, in descending order.
  //
  // If LMS is not in order, this sorts the LMS suffixes by their substrings up
  // to and including the next LMS symbol.
  auto Induce = [&] {
    std::vector<unsigned> SA(N), Pos = Bucket; // An empty entry of SA is 0.
    SA[Pos[S[N - 1]]++] = N - 1;
    for (unsigned I : LMS)
      SA[Pos[S[I]]++] = I;
    for (unsigned K = 0; K != N; ++K)
      if (unsigned I = SA[K]; I && S[I - 1] % 2 == 0)
        SA[Pos[S[I - 1]]++] = I - 1;
    Pos = Bucket;
    for (unsigned K = N; K--;)
      if (unsigned I = SA[K]; I && S[I - 1] % 2 == 1)
        SA[--Pos[S[I - 1] + 1]] = I - 1;
    return SA;
  };
  if (LMS.size() < 2)
    return Induce();

  // Rank the substrings. The LMS suffixes are ordered like the suffixes of the
  // string of ranks. No two LMS suffixes are adjacent, so I / 2 is unique.
  std::vector<unsigned> Ranks(N / 2 + 1);
  unsigned Rank = -1, Prev = N;
  for (unsigned I : Induce()) {
    if (!IsLMS(I))
      continue;
    unsigned A = I, B = Prev;
    while (std::max(A, B) < N && S[A] == S[B] && (A == I || !IsLMS(A)))
      ++A, ++B;
    Rank += std::max(A, B) == N || S[A] != S[B];
    Ranks[I / 2] = Rank;
    Prev = I;
  }
  for (auto [K, I] : enumerate(LMS))
    Ranks[K] = Ranks[I / 2];
  Ranks.resize(LMS.size());

  std::vector<unsigned> Order = buildSuffixArray(std::move(Ranks), Rank + 1);
  for (unsigned &I : Order)
    I = LMS[I];
  LMS = std::move(Order);
  return Induce();
}

void llvm::forEachRepeatedSubstring(
    ArrayRef<unsigned> Str, unsigned BoundaryStart, bool AllOccurrences,
    function_ref<void(unsigned Len, ArrayRef<unsigned> Starts)> Fn) {
  if (Str.size() < 2)
    return;
  assert(Str.back() >= BoundaryStart && "The last symbol must be unique");

  // Renumber the unique symbols to be dense.
  unsigned N = Str.size();
  unsigned NumSymbols = BoundaryStart;
  std::vector<unsigned> S(N);
  for (auto [Dst, C] : zip_equal(S, Str))
    Dst = C < BoundaryStart ? C : NumSymbols++;
  std::vector<unsigned> SA = buildSuffixArray(std::move(S), NumSymbols);

  // PLCP[I] is first the suffix before I in SA, then the length of their common
  // prefix. SA[0] uses the last suffix, with which it shares nothing.
  std::vector<unsigned> PLCP(N);
  PLCP[SA[0]] = N - 1;
  for (unsigned K = 1; K != N; ++K)
    PLCP[SA[K]] = SA[K - 1];
  for (unsigned I = 0, L = 0; I != N; ++I) {
    unsigned J = PLCP[I];
    while (Str[I + L] == Str[J + L])
      ++L;
    PLCP[I] = L;
    // Dropping the first symbol shortens the common prefix by at most 1.
    if (L)
      --L;
  }
  auto LCP = [&](unsigned K) { return PLCP[SA[K]]; };

  // The occurrences of a repeated substring are a maximal range of SA where
  // neighbors share at least Len symbols. The last suffix is the greatest and
  // shares nothing, which ends all ranges.
  struct Range {
    unsigned Len, Begin;
  };
  SmallVector<Range> Stack = {{0, 0}};
  SmallVector<unsigned> Starts;
  for (unsigned End = 1; End != N; ++End) {
    unsigned Begin = End - 1, L = LCP(End);
    while (Stack.back().Len > L) {
      unsigned Len = Stack.back().Len;
      Begin = Stack.pop_back_val().Begin;
      Starts.clear();
      for (unsigned K = Begin; K != End; ++K)
        if (AllOccurrences || std::max(LCP(K), LCP(K + 1)) == Len)
          Starts.push_back(SA[K]);
      if (Starts.size() < 2)
        continue;
      llvm::sort(Starts);
      Fn(Len, Starts);
    }
    if (L >= 2 && Stack.back().Len < L)
      Stack.push_back({L, Begin});
  }
}
