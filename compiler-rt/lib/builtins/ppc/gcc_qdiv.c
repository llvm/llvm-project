// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// long double __gcc_qdiv(long double x, long double y);
// This file implements the PowerPC 128-bit double-double division operation.
// This implementation is shamelessly cribbed from Apple's DDRT, circa 1993(!)

#include "DD.h"

long double __gcc_qdiv(long double a, long double b) {
  DD dst = {.ld = a}, src = {.ld = b};

  register double x = dst.s.hi, x1 = dst.s.lo, y = src.s.hi, y1 = src.s.lo;

  double tmp, q;

  q = x / y;

  // The quotient can be finite even if q overflows, but not if this does.
  // Halving x instead could turn it into zero.
  if (crt_isfinite(x * 0.75 / y))
    q = saturate(q);

  // Detect special cases
  if (q == 0.0) {
    dst.s.hi = q;
    dst.s.lo = 0.0;
    return dst.ld;
  }

  if (!crt_isfinite(q)) {
    dst.s.hi = q;
    dst.s.lo = 0.0;
    return dst.ld;
  }

  // The remainder loses bits to underflow if x or y is tiny. Scaling both is
  // exact and keeps the quotient.
  if (local_fabs(x) < 0x1.0p-969 || local_fabs(y) < 0x1.0p-969) {
    x *= 0x1.0p500;
    x1 *= 0x1.0p500;
    y *= 0x1.0p500;
    y1 *= 0x1.0p500;
  }

  tmp = -fmsub(q, y, x);
  tmp = ((tmp + x1) - y1 * q) / y;
  x = q + tmp;

  dst.s.lo = crt_isfinite(x) ? (q - x) + tmp : 0.0;
  dst.s.hi = x;

  return dst.ld;
}
