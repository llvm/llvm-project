//===--- clang/Basic/CharScan.h - Vectorized character scanning -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Helpers to advance over a run of characters that satisfy a predicate
///
/// Example usage (C is either a signed char or a GNU vector of signed chars):
///
/// \code
///   // Find the end of the line.
///   Ptr = charscan::skipUntil(Ptr, End, [](auto C) {
///     return (C == '\n') | (C == '\r');
///   });
/// \endcode
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_BASIC_CHARSCAN_H
#define LLVM_CLANG_BASIC_CHARSCAN_H

#include "llvm/ADT/bit.h"
#include "llvm/Support/Compiler.h"
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifndef CLANG_CHARSCAN_USE_VECTORS
#if defined(__GNUC__) && (defined(__SSE2__) || (defined(__ARM_NEON) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
#define CLANG_CHARSCAN_USE_VECTORS 1
#else
#define CLANG_CHARSCAN_USE_VECTORS 0
#endif
#endif

#if CLANG_CHARSCAN_USE_VECTORS
#if defined(__SSE2__)
#include <emmintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#endif

namespace clang {
namespace charscan {

namespace detail {
#if CLANG_CHARSCAN_USE_VECTORS
typedef signed char CharVec __attribute__((vector_size(16)));

template <bool Value>
LLVM_ATTRIBUTE_ALWAYS_INLINE int findFirstLane(CharVec Lanes) {
#if defined(__SSE2__)
  unsigned Bits = _mm_movemask_epi8((__m128i)Lanes);
  if (!Value)
    Bits ^= 0xFFFF;
  return Bits ? llvm::countr_zero(Bits) : -1;
#else // aarch64
  // Narrow each lane to 4 bits.
  uint64_t Bits = vget_lane_u64(
      vreinterpret_u64_u8(vshrn_n_u16((uint16x8_t)Lanes, 4)), 0);
  if (!Value)
    Bits = ~Bits;
  return Bits ? llvm::countr_zero(Bits) / 4 : -1;
#endif
}
#endif

template <bool StopValue, typename PredT>
LLVM_ATTRIBUTE_ALWAYS_INLINE const char *find(const char *Cur, const char *End,
                                              PredT Pred) {
#if CLANG_CHARSCAN_USE_VECTORS
  while (End - Cur >= ptrdiff_t(sizeof(CharVec))) {
    CharVec Chars;
    std::memcpy(&Chars, Cur, sizeof(Chars));
    int Lane = findFirstLane<StopValue>((CharVec)Pred(Chars));
    if (Lane >= 0)
      return Cur + Lane;
    Cur += sizeof(Chars);
  }
#endif

  while (Cur < End && bool(Pred(static_cast<signed char>(*Cur))) != StopValue)
    ++Cur;
  return Cur;
}
} // namespace detail

/// Returns a pointer to the first character in [\p Cur, \p End) for which
/// \p Pred is true, or \p End if there is none.
template <typename PredT>
LLVM_ATTRIBUTE_ALWAYS_INLINE const char *
skipUntil(const char *Cur, const char *End, PredT Pred) {
  return detail::find<true>(Cur, End, Pred);
}

/// Returns a pointer to the first character in [\p Cur, \p End) for which
/// \p Pred is false, or \p End if there is none.
template <typename PredT>
LLVM_ATTRIBUTE_ALWAYS_INLINE const char *
skipWhile(const char *Cur, const char *End, PredT Pred) {
  return detail::find<false>(Cur, End, Pred);
}

/// Matches any of the given characters.
template <char... Chars> struct AnyOf {
  template <typename T> LLVM_ATTRIBUTE_ALWAYS_INLINE auto operator()(T C) const {
    return (... | (C == Chars));
  }
};

/// Matches NUL, non-ASCII characters, and any of the given characters.
template <char... Chars> struct NulOrNonASCIIOr {
  template <typename T> LLVM_ATTRIBUTE_ALWAYS_INLINE auto operator()(T C) const {
    return ((C < 1) | ... | (C == Chars));
  }
};

using HorizontalWhitespace = AnyOf<' ', '\t', '\v', '\f'>;

struct AsciiIdentifierContinue {
  template <typename T> LLVM_ATTRIBUTE_ALWAYS_INLINE auto operator()(T C) const {
    return (((C | 0x20) >= 'a') & ((C | 0x20) <= 'z')) |
           ((C >= '0') & (C <= '9')) | (C == '_');
  }
};

} // namespace charscan
} // namespace clang

#endif // LLVM_CLANG_BASIC_CHARSCAN_H
