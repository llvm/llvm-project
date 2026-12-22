//===-- lib/builtins/ppc/floattitf.c - Convert int128->long double -*-C -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements converting a signed 128 bit integer to a 128bit IBM /
// PowerPC long double (double-double) value.
//
//===----------------------------------------------------------------------===//

#include "DD.h"

// Convert a signed 128-bit integer to long double: round it to double, then
// round the exact remainder.
long double __floattitf(__int128_t arg) {
  const double high = (double)arg;
  // high can be 2^127, which only fits in an unsigned integer.
  const __uint128_t highInt =
      arg < 0 ? (__uint128_t)(__int128_t)high : (__uint128_t)high;
  const double low = (double)(__int128_t)((__uint128_t)arg - highInt);

  // low can round to half an ulp of high, so renormalize.
  DD result;
  result.s.hi = high + low;
  result.s.lo = (high - result.s.hi) + low;
  return result.ld;
}
