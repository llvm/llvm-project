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

#include "hdr/stdint_proxy.h" // uint8_t
#include "hdr/types/size_t.h"
#include "src/__support/CPP/algorithm.h"     // cpp::max
#include "src/__support/CPP/span.h"          // cpp::span
#include "src/__support/macros/attributes.h" // LIBC_INLINE, LIBC_INLINE_VAR
#include "src/__support/macros/config.h"     // LIBC_NAMESPACE_DECL
#include "src/__support/macros/is_defined.h" // LLVM_LIBC_IS_DEFINED
#include "src/string/string_utils.h"         // internal::find_first_character

namespace LIBC_NAMESPACE_DECL {
namespace internal {

struct IdentityCanon {
  LIBC_INLINE constexpr unsigned char operator()(unsigned char ch) const {
    return ch;
  }
};

struct MaximalSuffix {
  size_t index;
  size_t period;
};

// Finds the lexicographically largest suffix of `needle` under byte
// canonicalizer `canon` (or the reversed order when `reverse` is true) and its
// smallest period. Taking the later split from both orderings gives a critical
// factorization of `needle`, where the local period at the split equals the
// global period of `needle`. `reverse` is a runtime parameter rather than a
// template argument so callers do not duplicate the loop body across both
// orderings.
template <typename Canon>
LIBC_INLINE constexpr MaximalSuffix
maximal_suffix(cpp::span<const unsigned char> needle, bool reverse,
               Canon canon) {
  size_t max_suffix = 0;
  size_t candidate = 1;
  size_t offset = 0;
  size_t period = 1;

  while (candidate + offset < needle.size()) {
    unsigned char cand_ch = canon(needle[candidate + offset]);
    unsigned char max_ch = canon(needle[max_suffix + offset]);

    if (cand_ch == max_ch) {
      if (offset + 1 != period) {
        ++offset;
      } else {
        // Completed one full period; advance to the next repetition.
        candidate += period;
        offset = 0;
      }
    } else if ((cand_ch < max_ch) != reverse) {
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

template <typename Canon>
LIBC_INLINE constexpr bool bytes_equal(cpp::span<const unsigned char> lhs,
                                       cpp::span<const unsigned char> rhs,
                                       Canon canon) {
  if (lhs.size() != rhs.size())
    return false;
  for (size_t i = 0; i < lhs.size(); ++i) {
    if (canon(lhs[i]) != canon(rhs[i]))
      return false;
  }
  return true;
}

// Haystack policy for a buffer with a known upfront byte length.
// Contract for HaystackPolicy:
//   - `ensure(pos, needle_len)` returns true iff `[pos, pos + needle_len)` is
//     within the haystack and safe to dereference. Callers only pass `pos` at
//     most `needle_len` beyond the last ensured position, so
//     `pos <= available().size()` for incremental policies.
//   - `operator[](idx)` returns the byte at offset `idx` within the ensured
//     prefix.
//   - `data()` returns the base pointer to the haystack bytes.
//   - `available()` returns the prefix of the haystack currently known to be
//     readable (with `size() >= pos + needle_len` whenever `ensure` just
//     returned true).
struct BoundedHaystack {
  cpp::span<const unsigned char> buf;

  LIBC_INLINE constexpr bool ensure(size_t pos, size_t needle_len) const {
    return needle_len <= buf.size() && pos <= buf.size() - needle_len;
  }

  LIBC_INLINE constexpr unsigned char operator[](size_t idx) const {
    return buf[idx];
  }

  LIBC_INLINE constexpr const unsigned char *data() const { return buf.data(); }

  LIBC_INLINE constexpr cpp::span<const unsigned char> available() const {
    return buf;
  }
};

LIBC_INLINE_VAR constexpr bool USE_STRSTR_TABLE =
    LLVM_LIBC_IS_DEFINED(LIBC_COPT_STRSTR_TABLE);

LIBC_INLINE constexpr unsigned char pair_hash(unsigned char a,
                                              unsigned char b) {
  return static_cast<unsigned char>((static_cast<unsigned>(a) * 3u) ^ b);
}

// Empty no-op stub used when `LIBC_COPT_STRSTR_TABLE` is not enabled.
template <bool Enabled> class SkipTable {
public:
  template <typename Canon>
  LIBC_INLINE constexpr SkipTable(cpp::span<const unsigned char>, Canon) {}

  template <typename Canon>
  LIBC_INLINE constexpr bool try_skip(cpp::span<const unsigned char>,
                                      cpp::span<const unsigned char>, size_t,
                                      Canon, size_t &, size_t &) const {
    return false;
  }
};

// 256-byte 2-byte pair-hash skip table clamped to the last 255 shifts.
// Each entry stores `1 + skip` (`0` = pair absent in the window, allowing an
// advance by `max_shift`).
template <> class SkipTable<true> {
  static constexpr size_t MAX_SKIP_WINDOW = 255;
  static_assert(MAX_SKIP_WINDOW <= 255,
                "entries store 1 + skip in uint8_t (0 marks absent)");

  uint8_t table[256] = {};
  size_t max_shift = 0;

public:
  template <typename Canon>
  LIBC_INLINE constexpr SkipTable(cpp::span<const unsigned char> needle,
                                  Canon canon)
      : max_shift((needle.size() - 1) < MAX_SKIP_WINDOW ? (needle.size() - 1)
                                                        : MAX_SKIP_WINDOW) {
    size_t win_start = needle.size() - 1 - max_shift;
    for (size_t i = win_start; i + 1 < needle.size(); ++i) {
      unsigned char h = pair_hash(canon(needle[i]), canon(needle[i + 1]));
      table[h] = static_cast<uint8_t>(needle.size() - 1 - i);
    }
  }

  // Attempts to advance `pos` from the last two bytes of the current
  // alignment. Requires `needle.size() >= 2` and
  // `available.size() >= pos + needle.size()` (i.e. `haystack.ensure` just
  // returned true). Returns true when `pos` was advanced and the caller should
  // re-check `haystack.ensure` before verifying the alignment. Resetting
  // `memory` on a skip preserves linear worst-case time because each reset
  // follows an advance of at least `max_shift` (absent pair) or `mem0 - 1`
  // (present pair when `memory > 0`), and any subsequent `v` mismatch pays for
  // its own scan.
  template <typename Canon>
  LIBC_INLINE constexpr bool try_skip(cpp::span<const unsigned char> available,
                                      cpp::span<const unsigned char> needle,
                                      size_t mem0, Canon canon, size_t &pos,
                                      size_t &memory) const {
    unsigned char h = pair_hash(canon(available[pos + needle.size() - 2]),
                                canon(available[pos + needle.size() - 1]));
    uint8_t entry = table[h];
    if (entry == 0) {
      pos += max_shift;
      memory = 0;
      size_t max_pos = available.size() - needle.size();
      while (pos <= max_pos) {
        unsigned char hh = pair_hash(canon(available[pos + needle.size() - 2]),
                                     canon(available[pos + needle.size() - 1]));
        entry = table[hh];
        if (entry != 0)
          break;
        pos += max_shift;
      }
      if (pos > max_pos)
        return true;
    }
    size_t skip = static_cast<size_t>(entry - 1);
    if (skip > 0) {
      // When `memory == mem0 > 0`, `haystack[pos..pos+mem0-1]` already matches
      // `needle[0..mem0-1]`. For any `1 <= d <= mem0 - 2`, a match at `pos + d`
      // requires overlap `needle[0..mem0-1-d] == needle[d..mem0-1]`, which
      // together with global period `period = m - mem0` forces
      // `needle[m-2-d..m-1-d] == needle[mem0-2-d..mem0-1-d] ==
      // needle[mem0-2..mem0-1] == needle[m-2..m-1]`, contradicting `skip > 0`.
      // Advancing by at least `mem0 - 1` is therefore sound (and tight).
      if (memory > 0 && skip < mem0 - 1)
        skip = mem0 - 1;
      pos += skip;
      memory = 0;
      return true;
    }
    return false;
  }
};

// Unified Two-Way search (Crochemore & Perrin, 1991): worst-case O(n + m) time
// and O(1) auxiliary space. Requires `needle.size() >= 2`. `canon` maps each
// `unsigned char` to its canonical comparison key (e.g. IdentityCanon or ASCII
// lowercase).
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
template <typename HaystackPolicy, typename Canon>
LIBC_INLINE constexpr unsigned char *
two_way_search(HaystackPolicy haystack, cpp::span<const unsigned char> needle,
               Canon canon) {
  MaximalSuffix normal = maximal_suffix(needle, /*reverse=*/false, canon);
  MaximalSuffix reversed = maximal_suffix(needle, /*reverse=*/true, canon);
  MaximalSuffix critical = (normal.index >= reversed.index) ? normal : reversed;

  size_t split = critical.index;
  size_t period = critical.period;

  size_t mem0 = 0;
  size_t step = 0;
  if (bytes_equal(needle.first(split), needle.subspan(period, split), canon)) {
    mem0 = needle.size() - period;
    step = period;
  } else {
    step = cpp::max(split, needle.size() - split) + 1;
  }

  SkipTable<USE_STRSTR_TABLE> skip_table(needle, canon);

  size_t pos = 0;
  size_t memory = 0;
  while (haystack.ensure(pos, needle.size())) {
    if (skip_table.try_skip(haystack.available(), needle, mem0, canon, pos,
                            memory))
      continue;
    size_t right = cpp::max(split, memory);
    while (right < needle.size() &&
           canon(haystack[pos + right]) == canon(needle[right]))
      ++right;
    if (right < needle.size()) {
      pos += right - split + 1;
      memory = 0;
      continue;
    }

    size_t left = split;
    while (left > memory &&
           canon(haystack[pos + left - 1]) == canon(needle[left - 1]))
      --left;
    if (left <= memory)
      return const_cast<unsigned char *>(haystack.data() + pos);
    pos += step;
    memory = mem0;
  }
  return nullptr;
}

} // namespace internal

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

  size_t remaining = static_cast<size_t>((end + needle_len - 1) - h);
  return internal::two_way_search(
      internal::BoundedHaystack{cpp::span<const unsigned char>(h, remaining)},
      cpp::span<const unsigned char>(n, needle_len), internal::IdentityCanon{});
}

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC_STRING_MEMORY_UTILS_INLINE_MEMMEM_H
