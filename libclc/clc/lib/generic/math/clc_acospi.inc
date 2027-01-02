//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Computes arccos(x).
//
// The incoming argument is first reduced by noting that arccos(x) is invalid
// for abs(x) > 1.
//
// For denormal and small arguments arccos(x) = pi/2 to machine accuracy.
//
// Remaining argument ranges are handled as follows:
// * For abs(x) <= 0.5 use:
//     arccos(x) = pi/2 - arcsin(x) = pi/2 - (x + x^3 * R(x^2))
//    where R(x^2) is a rational minimax approximation to (arcsin(x) - x)/x^3.
// * For abs(x) > 0.5 exploit the identity:
//     arccos(x) = pi - 2 * arcsin(sqrt(1 - x)/2)
//   together with the above rational approximation, and reconstruct the terms
//   carefully.
//
//===----------------------------------------------------------------------===//

#if __CLC_FPSIZE == 32

_CLC_DEF _CLC_OVERLOAD _CLC_CONST __CLC_FLOATN __clc_acospi(__CLC_FLOATN x) {
  const __CLC_FLOATN piinv = 0x1.45f306p-2f;

  __CLC_FLOATN ax = __clc_fabs(x);

  __CLC_FLOATN rt = __clc_mad(-0.5f, ax, 0.5f);
  __CLC_FLOATN x2 = ax * ax;
  __CLC_FLOATN r = ax > 0.5f ? rt : x2;

  __CLC_FLOATN u = __clc_mad(r, __clc_mad(r, __clc_mad(r, __clc_mad(r,
                 __clc_mad(r, __clc_mad(r,
                     0x1.8b01e4p-7f, 0x1.27336p-8f), 0x1.4cb3aap-7f), 0x1.d03062p-7f),
                     0x1.872ba8p-6f), 0x1.b2994ep-5f),
                     0x1.bbf85p-27f);

  __CLC_FLOATN s = __clc_sqrt_fast(r);
  // s + sl = sqrt(r)
  __CLC_FLOATN sl = __clc_fma(-s, s, r) * (0.5f * __clc_rsqrt_fast(r));
  sl = r == 0.0f ? 0.0f : sl;
  __CLC_FLOATN ztp = 2.0f * __clc_mad(s, u, __clc_mad(sl, piinv, piinv * s));
  __CLC_FLOATN ztn = 1.0f - ztp;
  __CLC_FLOATN zt = x < 0.0f ? ztn : ztp;
  // 0.5 - x/pi - x*u with a single final rounding
  __CLC_FLOATN z = __clc_fma(-x, piinv, 0.5f);
  z = z + __clc_fma(-x, u, __clc_fma(-x, piinv, 0.5f - z));
  return ax > 0.5f ? zt : z;
}

#elif __CLC_FPSIZE == 64

#define piinv 0x1.45f306dc9c883p-2

static _CLC_OVERLOAD _CLC_CONST __CLC_DOUBLEN __clc_acospi_identity(
    __CLC_DOUBLEN x, __CLC_DOUBLEN r, __CLC_DOUBLEN u, __CLC_DOUBLEN z) {
  __CLC_EP_PAIR s = __clc_ep_ldexp(__clc_ep_sqrt(r), 1);
  __CLC_EP_PAIR zp =
      __clc_ep_fast_add(__clc_ep_mul(piinv, s), __clc_ep_mul(s, u));
  __CLC_DOUBLEN zm = __clc_ep_fast_sub(1.0, zp).hi;
  z = x < 0.0 ? zm : zp.hi;
  z = x == -1.0 ? 1.0 : z;
  return x == 1.0 ? 0.0 : z;
}

_CLC_DEF _CLC_OVERLOAD _CLC_CONST __CLC_DOUBLEN __clc_acospi(__CLC_DOUBLEN x) {
  // Computes arccos(x).
  // The argument is first reduced by noting that arccos(x)
  // is invalid for abs(x) > 1. For denormal and small
  // arguments arccos(x) = pi/2 to machine accuracy.
  // Remaining argument ranges are handled as follows.
  // For abs(x) <= 0.5 use
  // arccos(x) = pi/2 - arcsin(x)
  // = pi/2 - (x + x^3*R(x^2))
  // where R(x^2) is a rational minimax approximation to
  // (arcsin(x) - x)/x^3.
  // For abs(x) > 0.5 exploit the identity:
  // arccos(x) = pi - 2*arcsin(sqrt(1-x)/2)
  // together with the above rational approximation, and
  // reconstruct the terms carefully.

  __CLC_DOUBLEN y = __clc_fabs(x);
  __CLC_LONGN transform = y >= 0.5;

  __CLC_DOUBLEN rt = __clc_mad(y, -0.5, 0.5);
  __CLC_DOUBLEN y2 = y * y;
  __CLC_DOUBLEN r = transform ? rt : y2;

  __CLC_DOUBLEN u = __clc_mad(r, __clc_mad(r, __clc_mad(r, __clc_mad(r,
                 __clc_mad(r, __clc_mad(r, __clc_mad(r, __clc_mad(r,
                 __clc_mad(r, __clc_mad(r, __clc_mad(r,
                     __clc_mad(r, 0x1.4ec5bf9642e32p-7, -0x1.586f90fb93cfep-8), 0x1.9b7d273c35116p-8), 0x1.0d15d60b04579p-9),
                     0x1.fc8cc693d7332p-9), 0x1.2195fc3a46e55p-8), 0x1.6a250ac354707p-8), 0x1.d2b0f0dd5e719p-8),
                     0x1.3ce5354d7daa4p-7), 0x1.d1a452b2c77c8p-7), 0x1.8723a1d5e63b4p-6), 0x1.b2995e7b7b29ep-5),
                     -0x1.176f5c1ab9f63p-56);

  __CLC_DOUBLEN z = __clc_mad(-x, piinv, 0.5);
  z = z + __clc_mad(-x, u, __clc_mad(-x, piinv, 0.5 - z));
  return transform ? __clc_acospi_identity(x, r, u, z) : z;
}

#undef piinv

#elif __CLC_FPSIZE == 16

_CLC_DEF _CLC_OVERLOAD _CLC_CONST __CLC_HALFN __clc_acospi(__CLC_HALFN x) {
  // Computes arccos(x).
  // The argument is first reduced by noting that arccos(x)
  // is invalid for abs(x) > 1 and arccos(-x) = arccos(x).
  // For denormal and small arguments arccos(x) = pi/2 to machine
  // accuracy. Remaining argument ranges are handled as follows.
  // For abs(x) <= 0.5 use
  // arccos(x) = pi/2 - arcsin(x)
  // = pi/2 - (x + x^3*R(x^2))
  // where R(x^2) is a rational minimax approximation to
  // (arcsin(x) - x)/x^3.
  // For abs(x) > 0.5 exploit the identity:
  // arccos(x) = pi - 2*arcsin(sqrt(1-x)/2)
  // together with the above rational approximation, and
  // reconstruct the terms carefully.

  const __CLC_FLOATN piinv = 0x1.45f306p-2f;
  // Evaluate in float so that only the final conversion rounds to half
  __CLC_FLOATN fx = __CLC_CONVERT_FLOATN(x);
  __CLC_FLOATN ax = __clc_fabs(fx);

  __CLC_FLOATN rt = __clc_mad(-0.5f, ax, 0.5f);
  __CLC_FLOATN x2 = ax * ax;
  __CLC_FLOATN r = ax > 0.5f ? rt : x2;

  __CLC_FLOATN u = r * __clc_mad(r, 0x1.ebc5e8p-6f, 0x1.ae67d4p-5f);

  __CLC_FLOATN s = __clc_sqrt_fast(r);
  __CLC_FLOATN ztp = 2.0f * __clc_mad(s, u, piinv * s);
  __CLC_FLOATN ztn = 1.0f - ztp;
  __CLC_FLOATN zt = fx < 0.0f ? ztn : ztp;
  __CLC_FLOATN z = 0.5f - __clc_mad(fx, u, piinv * fx);
  z = ax > 0.5f ? zt : z;

  return __CLC_CONVERT_HALFN(z);
}

#endif
