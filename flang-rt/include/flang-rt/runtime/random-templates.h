//===-- include/flang-rt/runtime/random-templates.h -------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef FLANG_RT_RUNTIME_RANDOM_TEMPLATES_H_
#define FLANG_RT_RUNTIME_RANDOM_TEMPLATES_H_

#include "descriptor.h"
#include "lock.h"
#include "numeric-templates.h"
#include "flang/Common/optional.h"
#include <algorithm>
#include <random>

namespace Fortran::runtime::random {

// Newer "Minimum standard", recommended by Park, Miller, and Stockmeyer in
// 1993. Same as C++17 std::minstd_rand, but explicitly instantiated for
// permanence.
using Generator =
    std::linear_congruential_engine<std::uint_fast32_t, 48271, 0, 2147483647>;

using GeneratedWord = typename Generator::result_type;
static constexpr std::uint64_t range{
    static_cast<std::uint64_t>(Generator::max() - Generator::min() + 1)};
static constexpr bool rangeIsPowerOfTwo{(range & (range - 1)) == 0};
static constexpr int rangeBits{
    64 - common::LeadingZeroBitCount(range) - !rangeIsPowerOfTwo};

extern Lock lock;
extern Generator generator;
extern common::optional<GeneratedWord> nextValue;

// Call only with lock held
static GeneratedWord GetNextValue() {
  GeneratedWord result;
  if (nextValue.has_value()) {
    result = *nextValue;
    nextValue.reset();
  } else {
    result = generator();
  }
  return result;
}

// Call only with lock held. Returns rangeBits random bits.
static GeneratedWord GetNextBits() {
  static constexpr GeneratedWord rangeMask{(GeneratedWord{1} << rangeBits) - 1};
  return (GetNextValue() - Generator::min()) & rangeMask;
}

// Generates k * 2**-PREC with k uniform in [0, 2**PREC). PREC is the
// precision of REAL, so every value is exactly representable and none rounds.
template <typename REAL, int PREC>
inline void GenerateReal(const Descriptor &harvest) {
  using Int = common::HostUnsignedIntType<PREC>;
  std::size_t elements{harvest.Elements()};
  SubscriptValue at[maxRank];
  harvest.GetLowerBounds(at);
  const REAL scale{LDEXPTy<REAL>::compute(REAL{1}, -PREC)};
  {
    CriticalSection critical{lock};
    for (std::size_t j{0}; j < elements; ++j) {
      Int fraction{0};
      for (int bits{0}; bits < PREC; bits += rangeBits) {
        int takeBits{std::min(rangeBits, PREC - bits)};
        fraction =
            (fraction << takeBits) | (GetNextBits() >> (rangeBits - takeBits));
      }
      *harvest.Element<REAL>(at) = static_cast<REAL>(fraction) * scale;
      harvest.IncrementSubscripts(at);
    }
  }
}

template <typename UINT>
inline void GenerateUnsigned(const Descriptor &harvest) {
  static constexpr std::size_t words{
      (8 * sizeof(UINT) + rangeBits - 1) / rangeBits};
  static constexpr int lastBits{
      static_cast<int>(8 * sizeof(UINT) - (words - 1) * rangeBits)};
  std::size_t elements{harvest.Elements()};
  SubscriptValue at[maxRank];
  harvest.GetLowerBounds(at);
  {
    CriticalSection critical{lock};
    for (std::size_t j{0}; j < elements; ++j) {
      UINT next{static_cast<UINT>(GetNextBits())};
      if constexpr (words > 1) {
        // Keep the first word whole and take the low bits of the last one.
        // Consecutive words are correlated, so truncating the first word, or
        // taking the high bits of the last, makes values repeat about twice
        // as often as they should.
        for (std::size_t k{1}; k < words; ++k) {
          int takeBits{k + 1 < words ? rangeBits : lastBits};
          next <<= takeBits;
          next |= GetNextBits() & ((GeneratedWord{1} << takeBits) - 1);
        }
      }
      *harvest.Element<UINT>(at) = next;
      harvest.IncrementSubscripts(at);
    }
  }
}

} // namespace Fortran::runtime::random

#endif // FLANG_RT_RUNTIME_RANDOM_TEMPLATES_H_
