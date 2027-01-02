//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma OPENCL FP_CONTRACT OFF

#if __CLC_FPSIZE == 32

_CLC_DEF _CLC_OVERLOAD _CLC_CONST __CLC_FLOATN __clc_acosh(__CLC_FLOATN x) {
  __CLC_INTN b = x >= 0x1.0p+64f;
  __CLC_FLOATN s = b ? 0x1.0p-64f : 1.0f;
  __CLC_FLOATN sx = x * s;
  __CLC_FLOATN s2 = s * s;

  // h = sx^2 - s^2 = hh + hl, where sx^2 >= s^2
  __CLC_FLOATN pp = sx * sx;
  __CLC_FLOATN pl = __clc_fma(sx, sx, -pp);
  __CLC_FLOATN hh = pp - s2;
  __CLC_FLOATN hl = ((pp - hh) - s2) + pl;

  // a = sx + sqrt(h), where sx >= sqrt(h)
  __CLC_FLOATN rh = __clc_sqrt_fast(hh);
  __CLC_FLOATN rl =
      (__clc_fma(-rh, rh, hh) + hl) * (0.5f * __clc_recip_fast(rh));
  rl = hh == 0.0f ? 0.0f : rl;
  __CLC_FLOATN ah = sx + rh;
  __CLC_EP_PAIR a = __clc_ep_make_pair(ah, ((sx - ah) + rh) + rl);
  __CLC_FLOATN z = __clc_ep_ln_hi(a, b ? 64 : 0);

  z = x == __CLC_GENTYPE_INF ? x : z;
  return x < 1.0f ? FLT_NAN : z;
}

#elif __CLC_FPSIZE == 64

_CLC_DEF _CLC_OVERLOAD _CLC_CONST __CLC_DOUBLEN __clc_acosh(__CLC_DOUBLEN x) {
  __CLC_LONGN b = x >= 0x1.0p+512;
  __CLC_DOUBLEN s = b ? 0x1.0p-512 : 1.0;
  __CLC_DOUBLEN sx = x * s;
  __CLC_DOUBLEN s2 = s * s;

  // h = sx^2 - s^2 = hh + hl, where sx^2 >= s^2
  __CLC_DOUBLEN pp = sx * sx;
  __CLC_DOUBLEN pl = __clc_fma(sx, sx, -pp);
  __CLC_DOUBLEN hh = pp - s2;
  __CLC_DOUBLEN hl = ((pp - hh) - s2) + pl;

  // a = sx + sqrt(h), where sx >= sqrt(h)
  __CLC_DOUBLEN rh = __clc_sqrt_fast(hh);
  __CLC_DOUBLEN rl =
      (__clc_fma(-rh, rh, hh) + hl) * (0.5 * __clc_recip_fast(rh));
  rl = hh == 0.0 ? 0.0 : rl;
  __CLC_DOUBLEN ah = sx + rh;
  __CLC_EP_PAIR a = __clc_ep_make_pair(ah, ((sx - ah) + rh) + rl);
  __CLC_DOUBLEN z = __clc_ep_ln_hi(a, __CLC_CONVERT_INTN(b) ? 512 : 0);

  z = x == __CLC_GENTYPE_INF ? x : z;
  return x < 1.0 ? DBL_NAN : z;
}

#elif __CLC_FPSIZE == 16

_CLC_DEF _CLC_OVERLOAD _CLC_CONST __CLC_HALFN __clc_acosh(__CLC_HALFN hx) {
  __CLC_FLOATN x = __CLC_CONVERT_FLOATN(hx);
  __CLC_FLOATN t = x + __clc_sqrt_fast(__clc_mad(x, x, -1.0f));
  __CLC_HALFN ret = __CLC_CONVERT_HALFN(__clc_log2_fast(t) * 0x1.62e430p-1f);

  return hx < 1.0h ? HALF_NAN : ret;
}

#endif
