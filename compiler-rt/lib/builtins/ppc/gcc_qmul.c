// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// long double __gcc_qmul(long double x, long double y);
// This file implements the PowerPC 128-bit double-double multiply operation.
// This implementation is shamelessly cribbed from Apple's DDRT, circa 1993(!)

#include "DD.h"

long double __gcc_qmul(long double x, long double y) {
  DD dst = {.ld = x}, src = {.ld = y};

  register double A = dst.s.hi, a = dst.s.lo, B = src.s.hi, b = src.s.lo;

  double ab, tmp, tau;

  ab = A * B;

  // The product can be finite even if ab overflows, but not if this does.
  // Halving A instead could turn it into zero.
  if (crt_isfinite(A * 0.75 * B))
    ab = saturate(ab);

  // Detect special cases
  if (ab == 0.0) {
    dst.s.hi = ab;
    dst.s.lo = 0.0;
    return dst.ld;
  }

  if (!crt_isfinite(ab)) {
    dst.s.hi = ab;
    dst.s.lo = 0.0;
    return dst.ld;
  }

  // Generic cases handled here.
  tmp = fmsub(A, B, ab);
  tmp += (A * b + a * B);
  tau = ab + tmp;

  dst.s.lo = crt_isfinite(tau) ? (ab - tau) + tmp : 0.0;
  dst.s.hi = tau;

  return dst.ld;
}
