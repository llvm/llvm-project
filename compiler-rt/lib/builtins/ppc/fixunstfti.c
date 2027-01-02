//===-- lib/builtins/ppc/fixunstfti.c - Convert long double->int128 *-C -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements converting the 128bit IBM/PowerPC long double (double-
// double) data type to an unsigned 128 bit integer.
//
//===----------------------------------------------------------------------===//

#include "../int_math.h"
#include "DD.h"

// Convert long double into an unsigned 128-bit integer.
__uint128_t __fixunstfti(long double input) {
  const DD x = {.ld = input};

  // If we are trying to convert a NaN, return the NaN bit pattern.
  if (crt_isnan(input))
    return (__uint128_t)0x7FF8000000000000ll << 64;

  if (x.s.hi < 1.0)
    return 0;

  // Saturate. The value is in range if hi is 2^128 and lo is negative.
  if (!(x.s.hi < 0x1.0p128 || (x.s.hi == 0x1.0p128 && x.s.lo < 0.0)))
    return ~(__uint128_t)0;

  // Convert hi modulo 2^128. If it has a fraction, lo cannot change the result.
  const __uint128_t high = x.s.hi < 0x1.0p128 ? (__uint128_t)x.s.hi : 0;
  if (high != 0 && (double)high != x.s.hi)
    return high;

  // Add lo rounded down.
  const __int128_t low = (__int128_t)x.s.lo;
  return high + low - ((double)low > x.s.lo);
}
