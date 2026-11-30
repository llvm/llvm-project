//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// \file 
// str{,case}cmp implementation
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC_STRING_MEMORY_UTILS_INLINE_STRCMP_H
#define LLVM_LIBC_SRC_STRING_MEMORY_UTILS_INLINE_STRCMP_H

#include "src/__support/macros/attributes.h" // LIBC_INLINE
#include "src/__support/macros/config.h" // LIBC_NAMESPACE_DECL
#include "src/string/string_length.h"
#include "src/string/memory_utils/utils.h"
#include <stddef.h>

namespace LIBC_NAMESPACE_DECL {

template <typename Comp>
LIBC_INLINE constexpr int inline_strcmp(const char *left, const char *right,
                                        Comp &&comp) {
  #if defined(__OPTIMIZE_SIZE__)
    // then use slow byte-based comparison

    for (; *left && !comp(*left, *right); ++left, ++right)
      ;

  #else
    // If pointers are aligned, use a faster (but larger) word-based comparison

    using Word = unsigned long;
    constexpr size_t kWordSize = sizeof(Word);
    bool both_aligned = !distance_to_align_down<kWordSize>(left) && !distance_to_align_down<kWordSize>(right);

    if (both_aligned) {
      /* If left and right are word-aligned, compare them a word at a time. */
      const Word *lc = reinterpret_cast<const Word *>(left);
      const Word *rc = reinterpret_cast<const Word *>(right);

      while (*lc == *rc) {
          /* If *lc and *rc are equal, and either contains a null character,
              then we've reached the end and the strings are equal.  */
          if (internal::word::has_zeroes<Word>(*lc))
              return 0;

          lc++;
          rc++;
      }

      left = reinterpret_cast<const char *>(lc);
      right = reinterpret_cast<const char *>(rc);
    }

    /* The last few bytes didn't match, so compare them one byte at a time */
    for (; *left && !comp(*left, *right); ++left, ++right)
      ;

  #endif /* not __OPTIMIZE_SIZE */

  return comp(*reinterpret_cast<const unsigned char *>(left),
              *reinterpret_cast<const unsigned char *>(right));
}

template <typename Comp>
LIBC_INLINE constexpr int inline_strncmp(const char *left, const char *right,
                                         size_t n, Comp &&comp) {
  if (n == 0)
    return 0;

  // TODO: Look at benefits for comparing words at a time.
  for (; n > 1; --n, ++left, ++right) {
    char lc = *left;
    if (!comp(lc, '\0') || comp(lc, *right))
      break;
  }
  return comp(*reinterpret_cast<const unsigned char *>(left),
              *reinterpret_cast<const unsigned char *>(right));
}

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC_STRING_MEMORY_UTILS_INLINE_STRCMP_H
