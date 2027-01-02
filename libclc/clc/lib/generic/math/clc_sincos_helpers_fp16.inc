//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma OPENCL FP_CONTRACT OFF

_CLC_DEF _CLC_OVERLOAD __CLC_INTN __clc_argReductionS(private __CLC_HALFN *r_lo,
                                                      __CLC_HALFN x) {
  const __CLC_FLOATN twobypi = 0x1.45f306p-1f;
  const __CLC_FLOATN pb2_a = 0x1.92p+0f;
  const __CLC_FLOATN pb2_b = 0x1.fap-12f;
  const __CLC_FLOATN pb2_c = 0x1.54442ep-20f;

  __CLC_FLOATN x_float = __CLC_CONVERT_FLOATN(x);
  __CLC_FLOATN rint = __clc_rint(x_float * twobypi);

  __CLC_FLOATN result = __clc_mad(
      rint, -pb2_c, __clc_mad(rint, -pb2_b, __clc_mad(rint, -pb2_a, x_float)));

  *r_lo = __CLC_CONVERT_HALFN(result);
  return __clc_select(__CLC_CONVERT_INTN(rint) & 0x3, (__CLC_INTN)0,
                      __CLC_CONVERT_UINTN(__clc_isnan(rint)));
}

_CLC_DEF _CLC_OVERLOAD __CLC_SINCOS_RET_GENTYPE
__clc_sincos_reduced_eval(__CLC_HALFN x) {
  __CLC_HALFN t = x * x;

  __CLC_SINCOS_RET_GENTYPE ret;
  ret.cos = __clc_mad(t, __clc_mad(t, 0x1.4b4p-5h, -0x1.ffcp-2h), 1.0h);
  ret.sin = __clc_mad(x, t * __clc_mad(t, 0x1.0bp-7h, -0x1.554p-3h), x);
  return ret;
}

_CLC_DEF _CLC_OVERLOAD _CLC_CONST __CLC_SINCOS_RET_GENTYPE
__clc_sincospi_reduced_eval(__CLC_HALFN x) {
  // Evaluate in float so that only the final conversion rounds to half
  __CLC_FLOATN fx = __CLC_CONVERT_FLOATN(x);
  __CLC_FLOATN t = fx * fx;
  __CLC_FLOATN sx =
      fx * __clc_mad(t, __clc_mad(t, 0x1.3f3f3cp+1f, -0x1.4aa618p+2f),
                     0x1.921f8ep+1f);
  __CLC_FLOATN cx =
      __clc_mad(t,
                __clc_mad(t, __clc_mad(t, -0x1.4e7de8p+0f, 0x1.03b068p+2f),
                          -0x1.3bd39cp+2f),
                1.0f);

  __CLC_SINCOS_RET_GENTYPE ret;
  ret.cos = __CLC_CONVERT_HALFN(cx);
  ret.sin = __CLC_CONVERT_HALFN(sx);
  return ret;
}
