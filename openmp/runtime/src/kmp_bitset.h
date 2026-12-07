/*
 * kmp_bitset.h -- a packed bitset
 */

//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef KMP_BITSET_H
#define KMP_BITSET_H

#include "kmp.h"

// A packed bitset implementation.  The size is fixed at allocation; the bits
// are allocated together with the header, in 64-bit chunks; any unused bits at
// the end of the last chunk are kept as zero.
//
// Several of the functions below accept a null bitset pointer, which they
// treat as an empty set.

typedef struct kmp_bitset {
  kmp_uint64 *bits;
  kmp_size_t bitsize;
  kmp_size_t num_chunks;
} kmp_bitset_t;

/// Allocate a bitset able to hold \c bitsize bits, all initially clear.
kmp_bitset_t *__kmp_bitset_alloc(kmp_info_t *thread, kmp_size_t bitsize);
/// Free a bitset allocated by __kmp_bitset_alloc.
void __kmp_bitset_free(kmp_info_t *thread, kmp_bitset_t *bitset);

/// Set bit \c bitnum.  Out-of-range bit numbers are ignored.
void __kmp_bitset_set(kmp_bitset_t *bitset, kmp_size_t bitnum);
/// Return TRUE if bit \c bitnum is set.
bool __kmp_bitset_test(kmp_bitset_t *bitset, kmp_size_t bitnum);
void __kmp_bitset_clearall(kmp_bitset_t *bitset);
void __kmp_bitset_setall(kmp_bitset_t *bitset);
/// Copy \c src to \c dst.  The two must be the same size.
void __kmp_bitset_copy(kmp_bitset_t *dst, const kmp_bitset_t *src);

/// a = b & c.
void __kmp_bitset_and(kmp_bitset_t *a, kmp_bitset_t *b, kmp_bitset_t *c);
/// a = b & ~c.
void __kmp_bitset_and_not(kmp_bitset_t *a, kmp_bitset_t *b, kmp_bitset_t *c);
/// a = b | c.
void __kmp_bitset_or(kmp_bitset_t *a, kmp_bitset_t *b, kmp_bitset_t *c);

bool __kmp_bitset_empty_p(kmp_bitset_t *bitset);
/// Return TRUE if \c b is a subset of \c a.
bool __kmp_bitset_subset_p(const kmp_bitset_t *a, const kmp_bitset_t *b);
/// Return TRUE if \c a and \c b have any bit in common.
bool __kmp_bitset_intersect_p(kmp_bitset_t *a, kmp_bitset_t *b);
/// Test two bitsets for equality.
bool __kmp_bitset_equal(kmp_bitset_t *a, kmp_bitset_t *b);
/// Compute a 64-bit hash value for a bitset that is equal whenever
/// __kmp_bitset_equal is true.
kmp_uint64 __kmp_bitset_signature(const kmp_bitset_t *bitset);
/// Return the number of bits that are set.
kmp_int32 __kmp_bitset_popcount(kmp_bitset_t *bitset);

#endif // KMP_BITSET_H
