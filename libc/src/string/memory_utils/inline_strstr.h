//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Implementation of inline_strstr.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC_STRING_MEMORY_UTILS_INLINE_STRSTR_H
#define LLVM_LIBC_SRC_STRING_MEMORY_UTILS_INLINE_STRSTR_H

#include "hdr/types/size_t.h"
#include "src/__support/CPP/algorithm.h"     // cpp::max
#include "src/__support/CPP/span.h"          // cpp::span
#include "src/__support/CPP/type_traits.h"   // cpp::is_same_v
#include "src/__support/macros/attributes.h" // LIBC_INLINE
#include "src/__support/macros/config.h"     // LIBC_NAMESPACE_DECL
#include "src/string/memory_utils/inline_memmem.h"
#include "src/string/string_utils.h"

namespace LIBC_NAMESPACE_DECL {
namespace internal {

// Haystack policy for a NUL-terminated string scanned incrementally in bounded
// chunks via internal::strnlen so early matches avoid traversing the rest of
// the haystack.
struct NullTerminatedHaystack {
  static constexpr size_t INITIAL_CHUNK_SIZE = 256;
  static constexpr size_t STEADY_CHUNK_SIZE = 2048;
  static constexpr size_t GROWTH_THRESHOLD = 1024;

  cpp::span<const unsigned char> known;
  bool at_end;

  LIBC_INLINE explicit NullTerminatedHaystack(const unsigned char *haystack,
                                              size_t initial_avail)
      : known(haystack, initial_avail), at_end(false) {}

  LIBC_INLINE bool ensure(size_t pos, size_t needle_len) {
    size_t avail = known.size();
    if (pos <= avail && needle_len <= avail - pos)
      return true;
    if (at_end)
      return false;
    // Callers advance `pos` by at most `needle_len`, so `pos <= avail`.
    size_t need = needle_len - (avail - pos);
    size_t base_chunk =
        (avail < GROWTH_THRESHOLD) ? INITIAL_CHUNK_SIZE : STEADY_CHUNK_SIZE;
    size_t chunk = cpp::max(need, base_chunk);
    size_t got = internal::strnlen(
        reinterpret_cast<const char *>(known.data() + avail), chunk);
    avail += got;
    known = cpp::span<const unsigned char>(known.data(), avail);
    if (got < chunk)
      at_end = true;
    return pos <= avail && needle_len <= avail - pos;
  }

  LIBC_INLINE unsigned char operator[](size_t idx) const { return known[idx]; }

  LIBC_INLINE const unsigned char *data() const { return known.data(); }

  LIBC_INLINE cpp::span<const unsigned char> available() const { return known; }
};

} // namespace internal

template <typename Canon>
LIBC_INLINE char *inline_strstr(const char *haystack, const char *needle,
                                Canon canon) {
  if (needle[0] == '\0')
    return const_cast<char *>(haystack);

  unsigned char c0 = canon(static_cast<unsigned char>(needle[0]));
  if (needle[1] == '\0') {
    if constexpr (cpp::is_same_v<Canon, internal::IdentityCanon>) {
      return internal::strchr_implementation(haystack, needle[0]);
    } else {
      for (const unsigned char *p =
               reinterpret_cast<const unsigned char *>(haystack);
           *p != '\0'; ++p) {
        if (canon(*p) == c0)
          return const_cast<char *>(reinterpret_cast<const char *>(p));
      }
      return nullptr;
    }
  }

  // Advance lazily to the first candidate matching needle[0].
  const unsigned char *h = reinterpret_cast<const unsigned char *>(haystack);
  while (*h != '\0' && canon(*h) != c0)
    ++h;
  if (*h == '\0')
    return nullptr;

  // Compact unified fast path for 2-4 byte needles without upfront strlen.
  if (needle[2] == '\0' || needle[3] == '\0' || needle[4] == '\0') {
    size_t nl = needle[2] == '\0' ? 2 : (needle[3] == '\0' ? 3 : 4);
    for (size_t i = 1; i < nl; ++i) {
      if (h[i] == '\0')
        return nullptr;
    }
    unsigned char n1 = canon(static_cast<unsigned char>(needle[1]));
    unsigned char n_mid = canon(static_cast<unsigned char>(needle[nl - 2]));
    unsigned char n_last = canon(static_cast<unsigned char>(needle[nl - 1]));
    for (;;) {
      if (canon(h[0]) == c0 && canon(h[1]) == n1 && canon(h[nl - 2]) == n_mid &&
          canon(h[nl - 1]) == n_last)
        return const_cast<char *>(reinterpret_cast<const char *>(h));
      if (h[nl] == '\0')
        return nullptr;
      ++h;
    }
  }

  // Measure needle length while checking that haystack has at least as many
  // non-NUL bytes from `h`.
  size_t needle_len = 0;
  for (; needle[needle_len] != '\0'; ++needle_len) {
    if (h[needle_len] == '\0')
      return nullptr;
  }

  return reinterpret_cast<char *>(internal::two_way_search(
      internal::NullTerminatedHaystack(h, needle_len),
      cpp::span<const unsigned char>(
          reinterpret_cast<const unsigned char *>(needle), needle_len),
      canon));
}

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC_STRING_MEMORY_UTILS_INLINE_STRSTR_H
