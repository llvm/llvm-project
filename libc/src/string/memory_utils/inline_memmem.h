//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Implementation of inline_memmem.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC_STRING_MEMORY_UTILS_INLINE_MEMMEM_H
#define LLVM_LIBC_SRC_STRING_MEMORY_UTILS_INLINE_MEMMEM_H

#include "hdr/types/size_t.h"
#include "src/__support/CPP/algorithm.h"     // cpp::max
#include "src/__support/CPP/span.h"          // cpp::span
#include "src/__support/macros/attributes.h" // LIBC_INLINE
#include "src/__support/macros/config.h"     // LIBC_NAMESPACE_DECL
#include "src/string/string_utils.h"         // internal::find_first_character

namespace LIBC_NAMESPACE_DECL {
namespace internal {

struct MaximalSuffix {
  size_t index;
  size_t period;
};

// Finds the lexicographically largest suffix of `needle` under `comp` (or the
// reversed order when `reverse` is true) and its smallest period. Taking the
// later split from both orderings gives a critical factorization of `needle`,
// where the local period at the split equals the global period of `needle`.
// `reverse` is a runtime parameter rather than a template argument so callers
// do not duplicate the loop body across both orderings.
template <typename Comp>
LIBC_INLINE constexpr MaximalSuffix
maximal_suffix(cpp::span<const unsigned char> needle, bool reverse, Comp comp) {
  size_t max_suffix = 0;
  size_t candidate = 1;
  size_t offset = 0;
  size_t period = 1;

  while (candidate + offset < needle.size()) {
    unsigned char cand_ch = needle[candidate + offset];
    unsigned char max_ch = needle[max_suffix + offset];
    int cmp = comp(cand_ch, max_ch);

    if (cmp == 0) {
      if (offset + 1 != period) {
        ++offset;
      } else {
        // Completed one full period; advance to the next repetition.
        candidate += period;
        offset = 0;
      }
    } else if ((cmp < 0) != reverse) {
      // Candidate is smaller; skip past it and extend the current period.
      candidate += offset + 1;
      offset = 0;
      period = candidate - max_suffix;
    } else {
      // Candidate is larger; it becomes the new maximal suffix.
      max_suffix = candidate;
      candidate = max_suffix + 1;
      offset = 0;
      period = 1;
    }
  }

  return {max_suffix, period};
}

template <typename Comp>
LIBC_INLINE constexpr bool bytes_equal(cpp::span<const unsigned char> lhs,
                                       cpp::span<const unsigned char> rhs,
                                       Comp comp) {
  if (lhs.size() != rhs.size())
    return false;
  for (size_t i = 0; i < lhs.size(); ++i) {
    if (comp(lhs[i], rhs[i]) != 0)
      return false;
  }
  return true;
}

// Haystack policy for a buffer with a known upfront byte length.
// Contract for HaystackPolicy:
//   - `ensure(pos, needle_len)` returns true iff `[pos, pos + needle_len)` is
//     within the haystack and safe to dereference. Callers only pass `pos` at
//     most `needle_len` beyond the last checked position, so `pos <= avail`
//     for incremental policies.
struct BoundedHaystack {
  size_t len;

  LIBC_INLINE constexpr bool ensure(size_t pos, size_t needle_len) const {
    return needle_len <= len && pos <= len - needle_len;
  }
};

// Unified Two-Way search (Crochemore & Perrin, 1991): worst-case O(n + m) time
// and O(1) auxiliary space. Requires `needle.size() >= 2`.
//
// The needle is split into `needle = u + v` at `split = |u|`. At each
// alignment, `v` is matched left-to-right and then `u` is matched
// right-to-left:
//   - A mismatch in `v` skips past the matched prefix of `v`.
//   - On a mismatch in `u`, when `u` repeats at `period`, `period` is the
//     global period of `needle`, so `step = period` and
//     `mem0 = needle.size() - period` avoids re-scanning the already-matched
//     prefix. Otherwise the global period exceeds `max(|u|, |v|)`, so
//     `mem0 = 0` and `step = max(|u|, |v|) + 1`.
template <typename HaystackPolicy, typename Comp>
LIBC_INLINE constexpr unsigned char *
two_way_search(const unsigned char *haystack, HaystackPolicy policy,
               cpp::span<const unsigned char> needle, Comp comp) {
  MaximalSuffix normal = maximal_suffix(needle, /*reverse=*/false, comp);
  MaximalSuffix reversed = maximal_suffix(needle, /*reverse=*/true, comp);
  MaximalSuffix critical = (normal.index >= reversed.index) ? normal : reversed;

  size_t split = critical.index;
  size_t period = critical.period;

  size_t mem0 = 0;
  size_t step = 0;
  if (bytes_equal(needle.first(split), needle.subspan(period, split), comp)) {
    mem0 = needle.size() - period;
    step = period;
  } else {
    step = cpp::max(split, needle.size() - split) + 1;
  }

  size_t pos = 0;
  size_t memory = 0;
  while (policy.ensure(pos, needle.size())) {
    size_t right = cpp::max(split, memory);
    while (right < needle.size() &&
           comp(haystack[pos + right], needle[right]) == 0)
      ++right;
    if (right < needle.size()) {
      pos += right - split + 1;
      memory = 0;
      continue;
    }

    size_t left = split;
    while (left > memory &&
           comp(haystack[pos + left - 1], needle[left - 1]) == 0)
      --left;
    if (left <= memory)
      return const_cast<unsigned char *>(haystack + pos);
    pos += step;
    memory = mem0;
  }
  return nullptr;
}

} // namespace internal

// Two-Way string matching (Crochemore & Perrin, 1991): worst-case O(n + m)
// time and O(1) space. `comp` must define a three-way total preorder (< 0,
// == 0, > 0).
template <typename Comp>
LIBC_INLINE constexpr void *
inline_memmem(const void *haystack, size_t haystack_len, const void *needle,
              size_t needle_len, Comp comp) {
  if (needle_len == 0)
    return const_cast<void *>(haystack);

  if (needle_len > haystack_len)
    return nullptr;

  const unsigned char *h = static_cast<const unsigned char *>(haystack);
  const unsigned char *n = static_cast<const unsigned char *>(needle);

  if (needle_len == 1) {
    for (size_t i = 0; i < haystack_len; ++i) {
      if (comp(h[i], n[0]) == 0)
        return const_cast<unsigned char *>(h + i);
    }
    return nullptr;
  }

  return internal::two_way_search(h, internal::BoundedHaystack{haystack_len},
                                  cpp::span<const unsigned char>(n, needle_len),
                                  comp);
}

// Exact-byte memmem with find_first_character acceleration for 1-byte needles,
// initial first-byte skipping, and compact 2-4 byte matching before falling
// back to Two-Way search for needles of length >= 5.
LIBC_INLINE void *inline_memmem(const void *haystack, size_t haystack_len,
                                const void *needle, size_t needle_len) {
  if (needle_len == 0)
    return const_cast<void *>(haystack);

  if (needle_len > haystack_len)
    return nullptr;

  const unsigned char *h = static_cast<const unsigned char *>(haystack);
  const unsigned char *n = static_cast<const unsigned char *>(needle);
  const unsigned char *end = h + (haystack_len - needle_len + 1);
  unsigned char c0 = n[0];

  h = static_cast<const unsigned char *>(
      internal::find_first_character(h, c0, static_cast<size_t>(end - h)));
  if (!h || needle_len == 1)
    return const_cast<unsigned char *>(h);

  if (needle_len <= 4) {
    unsigned char n1 = n[1];
    unsigned char n_mid = n[needle_len - 2];
    unsigned char n_last = n[needle_len - 1];
    for (;;) {
      if (h[1] == n1 && h[needle_len - 2] == n_mid &&
          h[needle_len - 1] == n_last)
        return const_cast<unsigned char *>(h);
      ++h;
      if (h >= end)
        return nullptr;
      if (*h != c0) {
        h = static_cast<const unsigned char *>(internal::find_first_character(
            h, c0, static_cast<size_t>(end - h)));
        if (!h)
          return nullptr;
      }
    }
  }

  constexpr auto BYTE_CMP = [](unsigned char lhs, unsigned char rhs) -> int {
    return lhs - rhs;
  };
  size_t remaining = static_cast<size_t>((end + needle_len - 1) - h);
  return internal::two_way_search(h, internal::BoundedHaystack{remaining},
                                  cpp::span<const unsigned char>(n, needle_len),
                                  BYTE_CMP);
}

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC_STRING_MEMORY_UTILS_INLINE_MEMMEM_H
