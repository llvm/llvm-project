//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if __CLC_FPSIZE == 32

_CLC_OVERLOAD _CLC_DEF __CLC_FLOATN __clc_atanpi(__CLC_FLOATN x) {
  __CLC_FLOATN v = __clc_fabs(x);
  __CLC_INTN g = v > 1.0f;

  __CLC_FLOATN vi = __clc_recip_fast(v);
  v = g ? vi : v;

  __CLC_FLOATN a = __clc_atanpi_reduced(v);

  __CLC_FLOATN y = 0.5f - a;
  a = g ? y : a;

  return __clc_copysign(a, x);
}

#elif __CLC_FPSIZE == 64

_CLC_OVERLOAD _CLC_DEF __CLC_DOUBLEN __clc_atanpi(__CLC_DOUBLEN x) {
  __CLC_DOUBLEN v = __clc_fabs(x);
  __CLC_LONGN g = v > 1.0;

  v = g ? (1.0 / v) : v;

  __CLC_DOUBLEN a = __clc_atanpi_reduced(v);
  __CLC_DOUBLEN y = 0.5 - a;
  a = g ? y : a;

  return __clc_copysign(a, x);
}

#elif __CLC_FPSIZE == 16

_CLC_OVERLOAD _CLC_DEF __CLC_HALFN __clc_atanpi(__CLC_HALFN x) {
  // Evaluate in float so that only the final conversion rounds to half
  __CLC_FLOATN v = __clc_fabs(__CLC_CONVERT_FLOATN(x));
  __CLC_INTN g = v > 1.0f;

  __CLC_FLOATN vi = __clc_recip_fast(v);
  v = g ? vi : v;

  __CLC_FLOATN vv = v * v;
  __CLC_FLOATN a =
      v * __clc_mad(
              vv,
              __clc_mad(
                  vv,
                  __clc_mad(vv, __clc_mad(vv, 0x1.f1ca04p-8f, -0x1.df6742p-6f),
                            0x1.e2f692p-5f),
                  -0x1.b07856p-4f),
              0x1.45f086p-2f);

  __CLC_FLOATN y = 0.5f - a;
  a = g ? y : a;

  return __clc_copysign(__CLC_CONVERT_HALFN(a), x);
}

#endif
