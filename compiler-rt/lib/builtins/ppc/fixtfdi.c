// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// int64_t __fixunstfdi(long double x);
// This file implements the PowerPC 128-bit double-double -> int64_t conversion

#include "DD.h"

uint64_t __fixunstfdi(long double);

uint64_t __fixtfdi(long double input) {
  const DD x = {.ld = input};

  // Convert the absolute value, saturate, and restore the sign.
  if (x.s.hi > 0.0) {
    const uint64_t result = __fixunstfdi(input);
    return result < INT64_MAX ? result : INT64_MAX;
  }

  // This includes NaN, which converts to INT64_MIN.
  const uint64_t result = __fixunstfdi(-input);
  return result < (uint64_t)INT64_MIN ? -result : (uint64_t)INT64_MIN;
}
