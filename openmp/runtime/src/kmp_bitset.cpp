/*
 * kmp_bitset.cpp -- a packed bitset
 */

//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "kmp_bitset.h"

#include <algorithm>
#include <bitset>
#include <cstring>

kmp_bitset_t *__kmp_bitset_alloc(kmp_info_t *thread, kmp_size_t bitsize) {
  kmp_size_t bytesize = (bitsize + 7) / 8;
  kmp_size_t num_chunks =
      (bytesize + sizeof(kmp_uint64) - 1) / sizeof(kmp_uint64);
  kmp_bitset_t *bitset = (kmp_bitset_t *)__kmp_fast_allocate(
      thread, sizeof(kmp_bitset_t) + sizeof(kmp_uint64) * num_chunks);
  bitset->bits = (kmp_uint64 *)&bitset[1];
  memset(bitset->bits, 0, sizeof(kmp_uint64) * num_chunks);
  bitset->bitsize = bitsize;
  bitset->num_chunks = num_chunks;
  return bitset;
}

void __kmp_bitset_free(kmp_info_t *thread, kmp_bitset_t *bitset) {
  __kmp_fast_free(thread, bitset);
}

void __kmp_bitset_set(kmp_bitset_t *bitset, kmp_size_t bitnum) {
  kmp_size_t chunk = bitnum / (8 * sizeof(kmp_uint64));
  if (bitnum < bitset->bitsize)
    bitset->bits[chunk] |= (kmp_uint64)1 << (bitnum & 63);
}

void __kmp_bitset_clearall(kmp_bitset_t *bitset) {
  if (bitset)
    memset(bitset->bits, 0, sizeof(kmp_int64) * bitset->num_chunks);
}

void __kmp_bitset_setall(kmp_bitset_t *bitset) {
  for (kmp_size_t chunk = 0; chunk < bitset->num_chunks; chunk++)
    bitset->bits[chunk] = ~(kmp_uint64)0;
  // Keep the unused bits at the end of the last chunk as zero.
  kmp_int32 last_chunk_numbits = bitset->bitsize & 63;
  if (last_chunk_numbits > 0)
    bitset->bits[bitset->num_chunks - 1] &=
        ~((~(kmp_uint64)0) << last_chunk_numbits);
}

void __kmp_bitset_copy(kmp_bitset_t *dst, const kmp_bitset_t *src) {
  KMP_ASSERT(dst->num_chunks == src->num_chunks);
  KMP_ASSERT(dst->bitsize == src->bitsize);
  memcpy(dst->bits, src->bits, sizeof(kmp_uint64) * dst->num_chunks);
}

/// Return TRUE if \c b is a subset of \c a.

bool __kmp_bitset_subset_p(const kmp_bitset_t *a, const kmp_bitset_t *b) {
  if (!b)
    return true;
  kmp_size_t chunk_max = std::max(a->num_chunks, b->num_chunks);
  for (kmp_size_t chunk = 0; chunk < chunk_max; chunk++) {
    kmp_uint64 a_bits = chunk < a->num_chunks ? a->bits[chunk] : 0;
    kmp_uint64 b_bits = chunk < b->num_chunks ? b->bits[chunk] : 0;
    if ((a_bits & b_bits) != b_bits)
      return false;
  }
  return true;
}

void __kmp_bitset_and(kmp_bitset_t *a, kmp_bitset_t *b, kmp_bitset_t *c) {
  kmp_size_t chunk_max = std::max(b->num_chunks, c->num_chunks);
  for (kmp_size_t chunk = 0; chunk < chunk_max; chunk++) {
    kmp_uint64 b_bits = chunk < b->num_chunks ? b->bits[chunk] : 0;
    kmp_uint64 c_bits = chunk < c->num_chunks ? c->bits[chunk] : 0;
    a->bits[chunk] = b_bits & c_bits;
  }
}

void __kmp_bitset_and_not(kmp_bitset_t *a, kmp_bitset_t *b, kmp_bitset_t *c) {
  if (!c)
    __kmp_bitset_copy(a, b);
  else {
    kmp_size_t chunk_max = std::max(b->num_chunks, c->num_chunks);
    for (kmp_size_t chunk = 0; chunk < chunk_max; chunk++) {
      kmp_uint64 b_bits = chunk < b->num_chunks ? b->bits[chunk] : 0;
      kmp_uint64 c_bits = chunk < c->num_chunks ? c->bits[chunk] : 0;
      a->bits[chunk] = b_bits & ~c_bits;
    }
  }
}

void __kmp_bitset_or(kmp_bitset_t *a, kmp_bitset_t *b, kmp_bitset_t *c) {
  if (!b && !c)
    __kmp_bitset_clearall(a);
  else if (!b)
    __kmp_bitset_copy(a, c);
  else if (!c)
    __kmp_bitset_copy(a, b);
  else {
    kmp_size_t chunk_max = std::max(b->num_chunks, c->num_chunks);
    for (kmp_size_t chunk = 0; chunk < chunk_max; chunk++) {
      kmp_uint64 b_bits = chunk < b->num_chunks ? b->bits[chunk] : 0;
      kmp_uint64 c_bits = chunk < c->num_chunks ? c->bits[chunk] : 0;
      a->bits[chunk] = b_bits | c_bits;
    }
  }
}

bool __kmp_bitset_empty_p(kmp_bitset_t *bitset) {
  if (!bitset)
    return true;
  for (kmp_size_t chunk = 0; chunk < bitset->num_chunks; chunk++) {
    if (bitset->bits[chunk] != 0)
      return false;
  }
  return true;
}

/// Test two bitsets for equality.  Note that any unused bits at the end of the
/// last chunk are kept as zero.

bool __kmp_bitset_equal(kmp_bitset_t *a, kmp_bitset_t *b) {
  if (!b)
    return __kmp_bitset_empty_p(a);
  kmp_size_t chunk_max = std::max(a->num_chunks, b->num_chunks);
  for (kmp_size_t chunk = 0; chunk < chunk_max; chunk++) {
    kmp_uint64 a_bits = chunk < a->num_chunks ? a->bits[chunk] : 0;
    kmp_uint64 b_bits = chunk < b->num_chunks ? b->bits[chunk] : 0;
    if (a_bits != b_bits)
      return false;
  }
  return true;
}

/// Compute a 64-bit hash value for a bitset that is equal whenever
/// __kmp_bitset_equal is true.

kmp_uint64 __kmp_bitset_signature(const kmp_bitset_t *bitset) {
  kmp_uint64 sig = 0;
  for (kmp_size_t chunk = 0; chunk < bitset->num_chunks; chunk++) {
    kmp_uint64 bits = bitset->bits[chunk];
    if (!bits)
      continue;
    // Mix the word together with its position, or a set moved wholesale from
    // one chunk to another would fold to the same signature.
    kmp_uint64 mixed = (bits ^ chunk) * 0x9e3779b97f4a7c15ull;
    mixed ^= mixed >> 29;
    mixed *= 0xbf58476d1ce4e5b9ull;
    sig ^= mixed ^ (mixed >> 32);
  }
  return sig;
}

bool __kmp_bitset_intersect_p(kmp_bitset_t *a, kmp_bitset_t *b) {
  if (!a || !b)
    return false;
  kmp_size_t chunk_max = std::max(a->num_chunks, b->num_chunks);
  for (kmp_size_t chunk = 0; chunk < chunk_max; chunk++) {
    kmp_uint64 a_bits = chunk < a->num_chunks ? a->bits[chunk] : 0;
    kmp_uint64 b_bits = chunk < b->num_chunks ? b->bits[chunk] : 0;
    if ((a_bits & b_bits) != 0)
      return true;
  }
  return false;
}

kmp_int32 __kmp_bitset_popcount(kmp_bitset_t *bitset) {
  if (!bitset)
    return 0;
  kmp_int32 accum = 0;
  for (kmp_int32 c = 0; c < bitset->num_chunks; c++) {
    accum += (kmp_int32)std::bitset<64>(bitset->bits[c]).count();
  }
  return accum;
}

bool __kmp_bitset_test(kmp_bitset_t *bitset, kmp_size_t bitnum) {
  if (!bitset)
    return false;
  kmp_size_t chunk = bitnum / (8 * sizeof(kmp_uint64));
  if (bitnum < bitset->bitsize)
    return (bitset->bits[chunk] & ((kmp_uint64)1 << (bitnum & 63))) != 0;
  else
    return false;
}
