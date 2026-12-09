//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clc/clc_as_type.h"
#include "clc/internal/math/clc_sw_fma.h"

#define __CLC_FLOAT_ONLY
#define __CLC_FUNCTION fma
#define __CLC_IMPL_FUNCTION(x) __clc_sw_fma
#define __CLC_BODY "clc/shared/ternary_def.inc"

#include "clc/math/gentype.inc"

#undef __CLC_IMPL_FUNCTION

#ifdef cl_khr_fp16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// Compute exact single-rounded fp16 FMA in fp32 using Knuth's TwoSum and
// round-to-odd (RTO) to avoid double rounding when converting back to fp16.
//
// Because each finite fp16 value has at most 11 significant bits (exponent in
// [-24, 15]) and fp32 has 24 (exponent in [-126, 127]), p = a32 * b32 is exact
// and every intermediate in TwoSum(p, c32) stays in the normal fp32 range (no
// overflow or subnormals, even under fp32 FTZ). TwoSum recovers the exact
// rounding error e = (p + c32) - s.
//
// Every fp16 normal, subnormal, and overflow midpoint has bit 0 == 0 in its
// fp32 representation. If e != 0 (ordered, leaving Inf/NaN untouched) and
// (s_bits & 1) == 0, nudging |s| by 1 fp32 ULP in the direction of e ensures
// the final fp32 -> fp16 conversion produces the exact single-rounded result.
_CLC_OVERLOAD _CLC_DEF half fma(half a, half b, half c) {
#pragma OPENCL FP_CONTRACT OFF
  float a32 = (float)a;
  float b32 = (float)b;
  float c32 = (float)c;

  float p = a32 * b32;
  float s = p + c32;
  float v = s - p;
  float sv = s - v;
  float e = (p - sv) + (c32 - v);

  uint s_bits = __clc_as_uint(s);
  uint e_bits = __clc_as_uint(e);
  int e_nz = (e < 0.0f) | (e > 0.0f);
  int s_even = (s_bits & 1u) == 0u;
  int adjust = e_nz & s_even;

  int sign_mask = __clc_as_int(s_bits ^ e_bits) >> 31;
  uint delta = __clc_as_uint(sign_mask) | 1u;
  uint final_bits = adjust ? (s_bits + delta) : s_bits;

  return (half)__clc_as_float(final_bits);
}

#define __CLC_HALF_ONLY
#define __CLC_BODY "clc/shared/ternary_def_scalarize.inc"
#include "clc/math/gentype.inc"
#endif
