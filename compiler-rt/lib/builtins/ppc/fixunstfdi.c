// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// uint64_t __fixunstfdi(long double x);
// This file implements the PowerPC 128-bit double-double -> uint64_t conversion

#include "DD.h"

uint64_t __fixunstfdi(long double input) {
  const DD x = {.ld = input};

  if (x.s.hi < 1.0)
    return 0;

  // Saturate. The value is in range if hi is 2^64 and lo is negative.
  if (!(x.s.hi < 0x1.0p64 || (x.s.hi == 0x1.0p64 && x.s.lo < 0.0)))
    return UINT64_MAX;

  // Convert hi modulo 2^64. If it has a fraction, lo cannot change the result.
  const uint64_t high = x.s.hi < 0x1.0p64 ? (uint64_t)x.s.hi : 0;
  if (high != 0 && (double)high != x.s.hi)
    return high;

  // Add lo rounded down.
  const int64_t low = (int64_t)x.s.lo;
  return high + low - (low > x.s.lo);
}
