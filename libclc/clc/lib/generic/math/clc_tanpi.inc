//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if __CLC_FPSIZE == 32

_CLC_DEF _CLC_OVERLOAD _CLC_CONST __CLC_GENTYPE
__clc_tanpi_reduced_eval(__CLC_GENTYPE x, __CLC_INTN is_odd) {
  __CLC_GENTYPE s = x * x;

  __CLC_GENTYPE t = __clc_mad(s, __clc_mad(s, __clc_mad(s, __clc_mad(s,
             __clc_mad(s, __clc_mad(s,
                 0x1.ebdc6cp+16f, 0x1.2649cp+7f), 0x1.8fbfcep+11f), 0x1.3cfa48p+9f),
                 0x1.4693p+7f), 0x1.466758p+5f), 0x1.4abbdap+3f);

  // th + tl = tan(pi*x)
  __CLC_GENTYPE c = __clc_fma(x * s, t, x * -0x1.777a5cp-24f);
  __CLC_GENTYPE th = __clc_fma(x, 0x1.921fb6p+1f, c);
  __CLC_GENTYPE tl = __clc_fma(x, 0x1.921fb6p+1f, -th) + c;

  // -1/(th + tl)
  __CLC_GENTYPE r = __clc_recip_fast(th);
  __CLC_GENTYPE tr =
      -__clc_fma(__clc_fma(-r, tl, __clc_fma(-r, th, 1.0f)), r, r);
  tr = x == 0.0f ? -__CLC_GENTYPE_INF : tr;

  return is_odd ? tr : th;
}

#elif __CLC_FPSIZE == 64

_CLC_DEF _CLC_OVERLOAD _CLC_CONST __CLC_DOUBLEN
__clc_tanpi_reduced_eval(__CLC_DOUBLEN x, __CLC_INTN is_odd) {
  __CLC_GENTYPE s = x * x;
  __CLC_GENTYPE t = __clc_mad(s, __clc_mad(s, __clc_mad(s, __clc_mad(s,
             __clc_mad(s, __clc_mad(s, __clc_mad(s, __clc_mad(s,
             __clc_mad(s, __clc_mad(s, __clc_mad(s, __clc_mad(s,
             __clc_mad(s,
                 0x1.44eb4e945befep+32, -0x1.1b1cbc79c1bc3p+30), 0x1.c976879e6052dp+27), -0x1.b4683789f7efap+22),
                 0x1.caf35c64b9bedp+21), 0x1.2f29496292dc4p+19), 0x1.48b9ee4204b27p+17), 0x1.45b5796997819p+15),
                 0x1.45f6c69bf8706p+13), 0x1.45f307cefe8e8p+11), 0x1.45f473ef3436bp+9), 0x1.45fff9b05abf5p+7),
                 0x1.466bc67763344p+5), 0x1.4abbce625bdf2p+3);

  // th + tl = tan(pi*x)
  __CLC_GENTYPE c = __clc_mad(x * s, t, x * 0x1.1a62633145c07p-53);
  __CLC_GENTYPE th = __clc_mad(x, 0x1.921fb54442d18p+1, c);
  __CLC_GENTYPE tl = __clc_mad(x, 0x1.921fb54442d18p+1, -th) + c;

  // -1/(th + tl)
  __CLC_GENTYPE r = __clc_recip_fast(th);
  __CLC_GENTYPE tr =
      -__clc_mad(__clc_mad(-r, tl, __clc_mad(-r, th, 1.0)), r, r);
  tr = x == 0.0 ? -__CLC_GENTYPE_INF : tr;

  return __CLC_CONVERT_LONGN(is_odd) ? tr : th;
}

#elif __CLC_FPSIZE == 16

_CLC_DEF _CLC_OVERLOAD _CLC_CONST __CLC_HALFN
__clc_tanpi_reduced_eval(__CLC_HALFN x, __CLC_INTN is_odd) {
  // Evaluate in float so that only the final conversion rounds to half
  __CLC_FLOATN fx = __CLC_CONVERT_FLOATN(x);
  __CLC_FLOATN s = fx * fx;
  __CLC_FLOATN t = __clc_mad(s, __clc_mad(s, 0x1.769084p+12f, 0x1.768acep+8f),
                             0x1.59481p+7f);
  t = fx *
      __clc_mad(s, __clc_mad(s, __clc_mad(s, t, 0x1.4540a6p+5f), 0x1.4ac24p+3f),
                0x1.921fbp+1f);

  __CLC_FLOATN tr = -__clc_recip_fast(t);

  return __CLC_CONVERT_HALFN(is_odd ? tr : t);
}

#endif

_CLC_DEF _CLC_OVERLOAD _CLC_CONST __CLC_GENTYPE __clc_tanpi(__CLC_GENTYPE x) {
  x = __clc_select(x, __CLC_GENTYPE_NAN,
                   __CLC_CONVERT_S_GENTYPE(__clc_isinf(x)));

  __CLC_GENTYPE absx = __clc_fabs(x);

  __CLC_GENTYPE reduced;
  __CLC_INTN n = __clc_piArgReductionS(&reduced, absx);

  __CLC_GENTYPE t = __clc_tanpi_reduced_eval(reduced, (n & 1) != 0);

  __CLC_S_GENTYPE n_1_or_2 = __CLC_CONVERT_S_GENTYPE((n == 1) || (n == 2));

  __CLC_S_GENTYPE flip = (n_1_or_2 && (reduced == __CLC_FP_LIT(0.0)))
                             ? __CLC_GENTYPE_S_SIGNBIT
                             : (__CLC_S_GENTYPE)0;

  __CLC_S_GENTYPE result = (__CLC_AS_S_GENTYPE(t) ^ flip) ^
                           (__CLC_AS_S_GENTYPE(x) & __CLC_GENTYPE_S_SIGNBIT);

  return __CLC_AS_GENTYPE(result);
}
