//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma OPENCL FP_CONTRACT OFF

#if __CLC_FPSIZE == 32

_CLC_DEF _CLC_OVERLOAD _CLC_CONST __CLC_FLOATN __clc_atanh(__CLC_FLOATN x) {
  __CLC_FLOATN y = __clc_fabs(x);
  // (1 + y)/(1 - y) = 2^e (1 + r)/(1 - r) with |r| <= 1/5, so that
  // atanh(y) = e*ln(2)/2 + atanh(r)
  __CLC_INTN ae;
  __CLC_FLOATN am = __clc_frexp((1.0f + y) * __clc_recip_fast(1.0f - y), &ae);
  __CLC_INTN e = ae - (am < (2.0f / 3.0f) ? 1 : 0);
  __CLC_FLOATN uh = 1.0f + y;
  __CLC_FLOATN ul = (1.0f - uh) + y;
  __CLC_FLOATN vh = 1.0f - y;
  __CLC_FLOATN vl = __clc_ldexp((1.0f - vh) - y, e);
  vh = __clc_ldexp(vh, e);

  // r = (u - v)/(u + v); u - v is exact in the high part
  __CLC_FLOATN nh = uh - vh;
  __CLC_FLOATN nl = ul - vl;
  __CLC_FLOATN dh = uh + vh;
  __CLC_FLOATN db = dh - uh;
  __CLC_FLOATN dl = ((uh - (dh - db)) + (vh - db)) + (ul + vl);
  __CLC_FLOATN rc = __clc_recip_fast(dh);
  __CLC_FLOATN q = nh * rc;
  __CLC_EP_PAIR r =
      __clc_ep_fast_add(q, __clc_fma(-q, dl, __clc_fma(-q, dh, nh) + nl) * rc);

  // atanh(r) = r + r^3 p(r^2)
  __CLC_FLOATN s = r.hi * r.hi;
  __CLC_FLOATN p = __clc_mad(s, __clc_mad(s, 0x1.36db58p-3f, 0x1.992b46p-3f),
                             0x1.5555b4p-2f);
  const __CLC_EP_PAIR ln2 = __clc_ep_make_pair(__CLC_FP_LIT(0x1.62e430p-2),
                                               __CLC_FP_LIT(-0x1.05c610p-30));
  __CLC_FLOATN z = __clc_ep_add(__clc_ep_mul(ln2, __CLC_CONVERT_GENTYPE(e)),
                                __clc_ep_fast_add(r, s * r.hi * p))
                       .hi;

  z = y > 1.0f ? FLT_NAN : z;
  z = y == 1.0f ? __CLC_GENTYPE_INF : z;
  return __clc_copysign(z, x);
}

#elif __CLC_FPSIZE == 64

_CLC_DEF _CLC_OVERLOAD _CLC_CONST __CLC_DOUBLEN __clc_atanh(__CLC_DOUBLEN x) {
  __CLC_DOUBLEN y = __clc_fabs(x);
  // (1 + y)/(1 - y) = 2^e (1 + r)/(1 - r) with |r| <= 1/5, so that
  // atanh(y) = e*ln(2)/2 + atanh(r)
  __CLC_INTN ae;
  __CLC_DOUBLEN am = __clc_frexp((1.0 + y) * __clc_recip_fast(1.0 - y), &ae);
  __CLC_INTN e = ae - (__CLC_CONVERT_INTN(am < (2.0 / 3.0)) ? 1 : 0);
  __CLC_DOUBLEN uh = 1.0 + y;
  __CLC_DOUBLEN ul = (1.0 - uh) + y;
  __CLC_DOUBLEN vh = 1.0 - y;
  __CLC_DOUBLEN vl = __clc_ldexp((1.0 - vh) - y, e);
  vh = __clc_ldexp(vh, e);

  // r = (u - v)/(u + v); u - v is exact in the high part
  __CLC_DOUBLEN nh = uh - vh;
  __CLC_DOUBLEN nl = ul - vl;
  __CLC_DOUBLEN dh = uh + vh;
  __CLC_DOUBLEN db = dh - uh;
  __CLC_DOUBLEN dl = ((uh - (dh - db)) + (vh - db)) + (ul + vl);
  __CLC_DOUBLEN rc = __clc_recip_fast(dh);
  __CLC_DOUBLEN q = nh * rc;
  __CLC_EP_PAIR r =
      __clc_ep_fast_add(q, __clc_fma(-q, dl, __clc_fma(-q, dh, nh) + nl) * rc);

  // atanh(r) = r + r^3 p(r^2)
  __CLC_DOUBLEN s = r.hi * r.hi;
  __CLC_DOUBLEN p = __clc_mad(s, __clc_mad(s, __clc_mad(s, __clc_mad(s,
             __clc_mad(s, __clc_mad(s,
                 0x1.3ab76bf559e2bp-4, 0x1.385386b47b09ap-4), 0x1.7474dd7f4df2ep-4), 0x1.c71c016291751p-4),
                 0x1.249249b27acf1p-3), 0x1.99999998ef7b6p-3), 0x1.5555555555780p-2);
  const __CLC_EP_PAIR ln2 = __clc_ep_make_pair(
      __CLC_FP_LIT(0x1.62e42fefa39efp-2), __CLC_FP_LIT(0x1.abc9e3b39803fp-57));
  __CLC_DOUBLEN z = __clc_ep_add(__clc_ep_mul(ln2, __CLC_CONVERT_GENTYPE(e)),
                                 __clc_ep_fast_add(r, s * r.hi * p))
                        .hi;

  z = y > 1.0 ? DBL_NAN : z;
  z = y == 1.0 ? __CLC_GENTYPE_INF : z;

  return __clc_copysign(z, x);
}

#elif __CLC_FPSIZE == 16

_CLC_DEF _CLC_OVERLOAD _CLC_CONST __CLC_HALFN __clc_atanh(__CLC_HALFN x) {
  __CLC_HALFN absx = __clc_fabs(x);
  __CLC_FLOATN absxf = __CLC_CONVERT_FLOATN(absx);
  __CLC_FLOATN t = (1.0f + absxf) * __clc_recip_fast(1.0f - absxf);
  __CLC_HALFN ret = __CLC_CONVERT_HALFN(__clc_log2_fast(t) * 0x1.62e430p-2f);
  ret = absx < 0x1.0p-7h ? absx : ret;

  ret = absx == 1.0h ? __CLC_GENTYPE_INF : ret;
  ret = (absx > 1.0h) || __clc_isnan(absx) ? HALF_NAN : ret;

  return __clc_copysign(ret, x);
}

#endif
