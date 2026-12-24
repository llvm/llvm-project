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
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/MemAlloc.h"
#include "llvm/Support/SwapByteOrder.h"
#include <cassert>
#include <cstddef>
#include <cstring>
#include <limits>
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

  unsigned NumInserts = 1 + divideCeil(Size, 4);
  Bits.reserve(Bits.size() + NumInserts);

  Bits.push_back(Size);
  if (!Size)
    return;

  unsigned Units = Size / 4;
  unsigned Pos = 0;
  const unsigned *Base = (const unsigned *)String.data();

  // If the string is aligned do a bulk transfer.
  if (!((intptr_t)Base & 3)) {
    Bits.append(Base, Base + Units);
    Pos = (Units + 1) * 4;
  } else {
    // Otherwise do it the hard way.
    // To be compatible with above bulk transfer, we need to take endianness
    // into account.
    static_assert(sys::IsBigEndianHost || sys::IsLittleEndianHost,
                  "Unexpected host endianness");
    if (sys::IsBigEndianHost) {
      for (Pos += 4; Pos <= Size; Pos += 4) {
        unsigned V = ((unsigned char)String[Pos - 4] << 24) |
                     ((unsigned char)String[Pos - 3] << 16) |
                     ((unsigned char)String[Pos - 2] << 8) |
                     (unsigned char)String[Pos - 1];
        Bits.push_back(V);
      }
    } else { // Little-endian host
      for (Pos += 4; Pos <= Size; Pos += 4) {
        unsigned V = ((unsigned char)String[Pos - 1] << 24) |
                     ((unsigned char)String[Pos - 2] << 16) |
                     ((unsigned char)String[Pos - 3] << 8) |
                     (unsigned char)String[Pos - 4];
        Bits.push_back(V);
      }
    }
  }

  // With the leftover bits.
  unsigned V = 0;
  // Pos will have overshot size by 4 - #bytes left over.
  // No need to take endianness into account here - this is always executed.
  switch (Pos - Size) {
  case 1:
    V = (V << 8) | (unsigned char)String[Size - 3];
    [[fallthrough]];
  case 2:
    V = (V << 8) | (unsigned char)String[Size - 2];
    [[fallthrough]];
  case 3:
    V = (V << 8) | (unsigned char)String[Size - 1];
    break;
  default:
    return; // Nothing left.
  }

  Bits.push_back(V);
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

static_assert(sizeof(FoldingSetNode *) % alignof(uint32_t) == 0 &&
                  alignof(FoldingSetNode *) >= alignof(uint32_t),
              "Trailing hash array must be suitably aligned");
static_assert(FoldingSetNodeIDRef::NotAHash == 0,
              "allocBuckets and clear assume NotAHash is zero");

// Empty default-sized and moved-from sets use this shared bucket+hash slot
// (NumBuckets == 1) and allocate on first insert, since most sets are never
// inserted into. insert() grows before placing a node, so the slot is never
// written.
namespace {
struct EmptyBucketStorage {
  FoldingSetNode *Bucket;
  uint32_t Hash;
};
} // namespace
static_assert(offsetof(EmptyBucketStorage, Hash) == sizeof(FoldingSetNode *),
              "Trailing hash array must immediately follow Buckets");

static const EmptyBucketStorage EmptyBucket = {};

static FoldingSetNode **emptyBuckets() {
  return reinterpret_cast<FoldingSetNode **>(
      const_cast<EmptyBucketStorage *>(&EmptyBucket));
}

static FoldingSetNode **allocBuckets(unsigned N) {
  constexpr size_t EntryBytes = sizeof(FoldingSetNode *) + sizeof(uint32_t);
  if (LLVM_UNLIKELY(size_t(N) >
                    std::numeric_limits<size_t>::max() / EntryBytes))
    report_bad_alloc_error("Allocation failed");
  auto **Buckets =
      static_cast<FoldingSetNode **>(safe_malloc(size_t(N) * EntryBytes));
  // Only the trailing hash array tracks occupancy; Buckets[I] is written
  // whenever Hashes[I] transitions away from NotAHash.
  memset(Buckets + N, 0, size_t(N) * sizeof(uint32_t));
  return Buckets;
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
  // NotAHash marks an empty slot, so only the hash array needs resetting.
  // Erase leaves no tombstones, so an empty table is already all NotAHash.
  if (NumNodes)
    memset(getHashes(), 0, size_t(NumBuckets) * sizeof(uint32_t));
  NumNodes = 0;
}

void FoldingSetBase::placeNode(FoldingSetNode *N, uint32_t Hash) {
  assert(Hash != FoldingSetNodeIDRef::NotAHash && "Hash must be normalized");
  unsigned Mask = NumBuckets - 1;
  uint32_t *Hashes = getHashes();
  unsigned I = Hash & Mask;
  while (Hashes[I] != FoldingSetNodeIDRef::NotAHash) {
    assert(Buckets[I] != N && "Node already in the folding set");
    I = (I + 1) & Mask;
  }
  Hashes[I] = Hash;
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
  if (NumNodes != 0) {
    const uint32_t *OldHashes = hashesFor(OldBuckets, OldNumBuckets);
    uint32_t *NewHashes = getHashes();
    FoldingSetNode **NewBuckets = Buckets;
    unsigned Mask = NewNumBuckets - 1;
    for (unsigned I = 0; I != OldNumBuckets; ++I) {
      uint32_t Hash = OldHashes[I];
      if (Hash == FoldingSetNodeIDRef::NotAHash)
        continue;
      unsigned J = Hash & Mask;
      while (NewHashes[J] != FoldingSetNodeIDRef::NotAHash)
        J = (J + 1) & Mask;
      NewHashes[J] = Hash;
      NewBuckets[J] = OldBuckets[I];
    }
  }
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
  uint32_t *Hashes = getHashes();
  unsigned I = Hash & Mask;
  for (;; I = (I + 1) & Mask) {
    uint32_t SlotHash = Hashes[I];
    if (LLVM_UNLIKELY(SlotHash == FoldingSetNodeIDRef::NotAHash))
      return false; // Not in folding set.
    if (SlotHash == Hash && Buckets[I] == N)
      break;
  }

  incrementEpoch();

  // Knuth TAOCP 6.4 Algorithm R: walk forward sliding each following entry
  // whose probe path crosses the hole.
  for (unsigned J = (I + 1) & Mask;; J = (J + 1) & Mask) {
    uint32_t Ideal = Hashes[J];
    if (Ideal == FoldingSetNodeIDRef::NotAHash)
      break;
    if (((I - Ideal) & Mask) < ((J - Ideal) & Mask)) {
      Buckets[I] = Buckets[J];
      Hashes[I] = Ideal;
      I = J;
    }
  }
  Hashes[I] = FoldingSetNodeIDRef::NotAHash;
  N->setFoldingSetHash(FoldingSetNodeIDRef::NotAHash);
  --NumNodes;
  return true;
}
