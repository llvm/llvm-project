//===-- Support/FoldingSet.cpp - Uniquing Hash Set --------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a hash set that can be used to remove duplication of
// nodes in a graph.
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/FoldingSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Allocator.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/SwapByteOrder.h"
#include <cassert>
#include <cstring>
using namespace llvm;

//===----------------------------------------------------------------------===//
// FoldingSetNodeIDRef Implementation

bool llvm::operator<(FoldingSetNodeIDRef LHS, FoldingSetNodeIDRef RHS) {
  if (LHS.size() != RHS.size())
    return LHS.size() < RHS.size();
  return memcmp(LHS.data(), RHS.data(), LHS.size() * sizeof(unsigned)) < 0;
}

//===----------------------------------------------------------------------===//
// FoldingSetNodeID Implementation

void FoldingSetNodeID::AddString(StringRef String) {
  unsigned Size = String.size();
  unsigned Units = Size / 4;
  unsigned Rem = Size % 4;
  unsigned OldSize = Bits.size();
  unsigned NumInserts = 1 + Units + (Rem ? 1 : 0);
  Bits.resize_for_overwrite(OldSize + NumInserts);

  unsigned *Dst = Bits.data() + OldSize;
  *Dst++ = Size;
  if (!Size)
    return;

  if (Units) {
    memcpy(Dst, String.data(), Units * 4);
    Dst += Units;
  }

  // With the leftover bits.
  if (Rem) {
    unsigned V = 0;
    switch (Rem) {
    case 3:
      V = (V << 8) | (unsigned char)String[Size - 3];
      [[fallthrough]];
    case 2:
      V = (V << 8) | (unsigned char)String[Size - 2];
      [[fallthrough]];
    case 1:
      V = (V << 8) | (unsigned char)String[Size - 1];
      break;
    }
    *Dst = V;
  }
}

void FoldingSetNodeID::AddNodeID(const FoldingSetNodeID &ID) {
  Bits.append(ID.Bits.begin(), ID.Bits.end());
}

FoldingSetNodeIDRef
FoldingSetNodeID::Intern(BumpPtrAllocator &Allocator) const {
  unsigned *New = Allocator.Allocate<unsigned>(Bits.size());
  llvm::uninitialized_copy(Bits, New);
  return FoldingSetNodeIDRef(New, Bits.size());
}

//===----------------------------------------------------------------------===//
// FoldingSetBase Implementation

// Smallest table, and the default size (Log2InitSize = 6).
constexpr unsigned MinTableSize = 64;

// Empty default-sized and moved-from sets use this shared bucket
// (NumBuckets == 1) and allocate on first insert, since most sets are never
// inserted into. insert() grows before placing a node, so the bucket is never
// written.
static FoldingSetNode *const EmptyBucket[1] = {};

static FoldingSetNode **emptyBuckets() {
  return const_cast<FoldingSetNode **>(EmptyBucket);
}

static FoldingSetNode **allocBuckets(unsigned N) {
  return static_cast<FoldingSetNode **>(
      safe_calloc(N, sizeof(FoldingSetNode *)));
}

FoldingSetBase::FoldingSetBase(unsigned Log2InitSize) {
  assert(5 < Log2InitSize && Log2InitSize < 32 &&
         "Initial hash table size out of range");
  NumBuckets = 1u << Log2InitSize;
  if (NumBuckets == MinTableSize) {
    Buckets = emptyBuckets();
    NumBuckets = 1;
  } else {
    Buckets = allocBuckets(NumBuckets);
  }
}

FoldingSetBase::FoldingSetBase(FoldingSetBase &&Arg)
    : Buckets(std::exchange(Arg.Buckets, emptyBuckets())),
      NumBuckets(std::exchange(Arg.NumBuckets, 1)),
      NumNodes(std::exchange(Arg.NumNodes, 0)) {
  Arg.incrementEpoch();
}

FoldingSetBase &FoldingSetBase::operator=(FoldingSetBase &&RHS) {
  if (this == &RHS)
    return *this;

  incrementEpoch();
  RHS.incrementEpoch();
  if (NumBuckets > 1)
    free(Buckets);
  Buckets = std::exchange(RHS.Buckets, emptyBuckets());
  NumBuckets = std::exchange(RHS.NumBuckets, 1);
  NumNodes = std::exchange(RHS.NumNodes, 0);
  return *this;
}

FoldingSetBase::~FoldingSetBase() {
  if (NumBuckets > 1)
    free(Buckets);
}

void FoldingSetBase::clear() {
  incrementEpoch();
  // Stale hashes are unreachable, so only the occupancy needs resetting. Erase
  // leaves no tombstones, so an empty table is already all null.
  if (NumNodes)
    memset(Buckets, 0, NumBuckets * sizeof(FoldingSetNode *));
  NumNodes = 0;
}

void FoldingSetBase::placeNode(FoldingSetNode *N, uint32_t Hash) {
  unsigned Mask = NumBuckets - 1;
  unsigned I = Hash & Mask;
  while (Buckets[I]) {
    assert(Buckets[I] != N && "Node already in the folding set");
    I = (I + 1) & Mask;
  }
  Buckets[I] = N;
  ++NumNodes;
}

void FoldingSetBase::grow(unsigned MinNumBuckets) {
  unsigned NewNumBuckets =
      std::max(MinTableSize, llvm::bit_ceil(MinNumBuckets));
  assert(NewNumBuckets > NumBuckets && "Can't shrink a folding set");

  incrementEpoch();
  FoldingSetNode **OldBuckets =
      std::exchange(Buckets, allocBuckets(NewNumBuckets));
  unsigned OldNumBuckets = std::exchange(NumBuckets, NewNumBuckets);
  NumNodes = 0;
  for (unsigned I = 0; I != OldNumBuckets; ++I)
    if (FoldingSetNode *N = OldBuckets[I])
      placeNode(N, N->getFoldingSetHash());
  if (OldNumBuckets > 1)
    free(OldBuckets);
}

void FoldingSetBase::reserve(unsigned N) {
  if (N * 4 <= NumBuckets * 3)
    return;
  // N + (N + 2) / 3 is ceil(4N/3).
  grow(N + (N + 2) / 3);
}

void FoldingSetBase::insert(FoldingSetNode *N, FoldingSetInsertToken Token) {
  assert(N && "Cannot insert a null node");
  assert(Token && "Invalid token!");
  incrementEpoch();
  if (LLVM_UNLIKELY((NumNodes + 1) * 4 > NumBuckets * 3))
    grow(NumBuckets * 2);
  uint32_t Hash = Token.Hash;
  placeNode(N, Hash);
  N->setFoldingSetHash(Hash);
}

bool FoldingSetBase::erase(FoldingSetNode *N) {
  uint32_t Hash = N->getFoldingSetHash();
  if (Hash == FoldingSetNodeIDRef::NotAHash)
    return false; // Never inserted.

  unsigned Mask = NumBuckets - 1;
  unsigned I = Hash & Mask;
  while (Buckets[I] != N) {
    if (LLVM_UNLIKELY(!Buckets[I]))
      return false; // Not in folding set.
    I = (I + 1) & Mask;
  }

  incrementEpoch();

  // Knuth TAOCP 6.4 Algorithm R: walk forward sliding each following entry
  // whose probe path crosses the hole.
  for (unsigned J = (I + 1) & Mask; Buckets[J]; J = (J + 1) & Mask) {
    unsigned Ideal = Buckets[J]->getFoldingSetHash();
    if (((I - Ideal) & Mask) < ((J - Ideal) & Mask)) {
      Buckets[I] = Buckets[J];
      I = J;
    }
  }
  Buckets[I] = nullptr;
  N->setFoldingSetHash(FoldingSetNodeIDRef::NotAHash);
  --NumNodes;
  return true;
}
