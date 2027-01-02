//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Support/SuffixArray.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include <algorithm>
#include <cstdint>
#include <functional>
#include <numeric>
#include <vector>

using namespace llvm;

// Write the start indices of the suffixes of S to SA in lexicographical order.
// S and SA are disjoint, equally sized buffers. Symbols from BoundaryStart
// on are unique and ordered by their position in S, regardless of their
// numeric values. If present, they include the last symbol.
//
// This is SA-IS (Nong, Zhang and Chan, "Two Efficient Algorithms for Linear
// Time Suffix Array Construction"). An ordinary suffix is S-type if it is
// less than the one to its right. Otherwise, or if it is the last one, it is
// L-type. An S-type suffix immediately following an L-type one is LMS.
static void buildSuffixArray(ArrayRef<unsigned> S, unsigned BoundaryStart,
                             MutableArrayRef<unsigned> SA) {
  unsigned N = S.size();

  enum SuffixType : uint8_t { Boundary, LType, SType, LMSType };
  std::vector<SuffixType> Type(S.size() + 1);
  std::vector<unsigned> Bucket(BoundaryStart + 1);
  unsigned M = 0, OrdinaryEnd = N;
  SuffixType NextType = LType;
  for (unsigned I = N, STypeLimit = 0; I--;) {
    unsigned C = S[I];
    ++Bucket[std::min(C, BoundaryStart)];

    // An ordinary predecessor is S-type if its symbol is less than C,
    // or equal to C when this suffix is S-type. C + IsS cannot overflow
    // since IsS implies C < STypeLimit.
    bool IsS = C < STypeLimit;
    STypeLimit = C + IsS;
    SuffixType Cur = IsS ? SType : LType;
    if (C >= BoundaryStart)
      Cur = Boundary;

    // An S-type suffix following a boundary need not seed induction.
    // Its predecessor is already in place. Type[N] absorbs the first write.
    bool IsLMS = NextType == SType && Cur == LType;
    Type[I + 1] = IsLMS ? LMSType : NextType;

    // Collect LMS starts at the front and boundary suffixes at the back.
    // We can write both ends unconditionally. If I + 1 is LMS, it cannot
    // be a boundary, so at least two slots remain for I and I + 1.
    SA[M] = I + 1;
    M += IsLMS;
    SA[OrdinaryEnd - 1] = I;
    OrdinaryEnd -= Cur == Boundary;
    NextType = Cur;
  }
  Type[0] = NextType;

  // The last slot counts all boundaries. After the scan it holds the
  // number of ordinary suffixes.
  std::exclusive_scan(Bucket.begin(), Bucket.end(), Bucket.begin(), 0u);

  auto OrdinarySA = SA.take_front(OrdinaryEnd);
  auto BoundarySA = SA.drop_front(OrdinaryEnd);
  auto Order = OrdinarySA.slice(0, M);
  // Save the LMS starts in text order before induction overwrites Order.
  std::vector<unsigned> LMS(Order.rbegin(), Order.rend());

  // Sort all suffixes, given the order of the LMS ones. Suffixes with the same
  // first symbol are ordered like the ones to their right. Reaching a suffix
  // places the one to its left: L-type ones in ascending order, then S-type
  // ones, including LMS, in descending order.
  //
  // If LMS is not in order, this sorts the LMS suffixes by their substrings up
  // to and including the next LMS symbol or boundary.
  auto Induce = [&] {
    llvm::fill(OrdinarySA, 0u); // An empty entry of SA is 0.
    std::vector<unsigned> Pos = Bucket;
    // L-type suffixes precede S-type suffixes within a bucket. Traverse
    // LMS backwards to preserve its order as we fill the bucket tails.
    for (unsigned I : reverse(LMS))
      OrdinarySA[--Pos[S[I] + 1]] = I;

    Pos = Bucket;
    if (BoundarySA.empty()) // Recursive inputs have no boundaries.
      OrdinarySA[Pos[S[N - 1]]++] = N - 1;

    // An ordinary suffix preceding a boundary is S-type, so only the
    // backward pass needs to visit boundary suffixes.
    for (unsigned I : OrdinarySA)
      if (I && Type[I - 1] == LType)
        OrdinarySA[Pos[S[I - 1]]++] = I - 1;
    Pos = Bucket;
    for (unsigned I : reverse(SA))
      if (I && (Type[I - 1] == SType || Type[I - 1] == LMSType))
        OrdinarySA[--Pos[S[I - 1] + 1]] = I - 1;
  };
  Induce();
  if (M < 2)
    return;

  // Rank the substrings. The LMS suffixes are ordered like the suffixes of the
  // string of ranks. No two LMS suffixes are adjacent, so I / 2 is unique.
  auto SameSymbolAndType = [&](unsigned A, unsigned B) {
    return std::max(A, B) < N && S[A] == S[B] && Type[A] == Type[B];
  };
  std::vector<unsigned> Ranks(N / 2 + 1);
  unsigned Rank = -1, Prev = N;
  for (unsigned I : OrdinarySA) {
    if (Type[I] != LMSType)
      continue;
    unsigned A = I, B = Prev;
    while (SameSymbolAndType(A, B) && (A == I || Type[A] != LMSType))
      ++A, ++B;
    Rank += !SameSymbolAndType(A, B);
    Ranks[I / 2] = Rank;
    Prev = I;
  }

  if (Rank + 1 == M) {
    // Distinct LMS substrings determine the order of the LMS suffixes.
    for (unsigned I : LMS)
      Order[Ranks[I / 2]] = I;
    std::vector<unsigned>().swap(Ranks);
  } else {
    // Each LMS start and its L-type predecessor form a disjoint pair of
    // ordinary suffixes, so Order and Reduced both fit in OrdinarySA.
    auto Reduced = OrdinarySA.slice(M, M);
    for (auto [K, I] : enumerate(LMS))
      Reduced[K] = Ranks[I / 2];
    std::vector<unsigned>().swap(Ranks);

    buildSuffixArray(Reduced, Rank + 1, Order);
    for (unsigned &I : Order)
      I = LMS[I];
  }
  llvm::copy(Order, LMS.begin());
  Induce();
}

void llvm::forEachRepeatedSubstring(
    ArrayRef<unsigned> Str, unsigned BoundaryStart, bool AllOccurrences,
    function_ref<void(unsigned Len, ArrayRef<unsigned> Starts)> Fn) {
  if (Str.size() < 2)
    return;
  assert(Str.back() >= BoundaryStart && "The last symbol must be unique");

  unsigned N = Str.size();
  std::vector<unsigned> SA(N);
  buildSuffixArray(Str, BoundaryStart, SA);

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
  SmallVector<unsigned> Filtered;
  for (unsigned End = 1; End != N; ++End) {
    unsigned Begin = End - 1, L = LCP(End);
    while (Stack.back().Len > L) {
      unsigned Len = Stack.back().Len;
      Begin = Stack.pop_back_val().Begin;
      MutableArrayRef<unsigned> Starts;
      if (AllOccurrences) {
        // Later LCP queries never revisit this range. Enclosing ranges
        // need only the set of starts, so we can sort in place.
        Starts = MutableArrayRef(SA).slice(Begin, End - Begin);
      } else {
        Filtered.clear();
        for (unsigned K = Begin; K != End; ++K)
          if (std::max(LCP(K), LCP(K + 1)) == Len)
            Filtered.push_back(SA[K]);
        if (Filtered.size() < 2)
          continue;
        Starts = Filtered;
      }
      // Pass a comparator to avoid qsort's indirect calls.
      llvm::sort(Starts, std::less<>());
      Fn(Len, Starts);
    }
    if (L >= 2 && Stack.back().Len < L)
      Stack.push_back({L, Begin});
  }
}
