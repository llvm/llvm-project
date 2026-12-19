//===-- fixhfti.c - Implement __fixhfti -----------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "int_lib.h"

#if defined(CRT_HAS_128BIT) && defined(COMPILER_RT_HAS_FLOAT16)
#include <string.h>

COMPILER_RT_ABI ti_int __fixhfti(_Float16 a) {
  const ti_int fixint_max = (ti_int)((~(tu_int)0) / 2);
  const ti_int fixint_min = -fixint_max - 1;
  uint16_t aRep;
  memcpy(&aRep, &a, sizeof(aRep));
  const uint16_t aAbs = aRep & 0x7fffU;
  const int sign = (aRep & 0x8000U) ? -1 : 1;
  const int exponent = (int)(aAbs >> 10) - 15;
  const uint32_t significand = (aAbs & 0x03ffU) | 0x0400U;

  if (exponent < 0)
    return 0;

  if (aAbs >= 0x7c00U)
    return sign == 1 ? fixint_max : fixint_min;

  if (exponent < 10)
    return (ti_int)(sign * (int32_t)(significand >> (10 - exponent)));
  return (ti_int)(sign * (int32_t)(significand << (exponent - 10)));
}

#endif // CRT_HAS_128BIT && COMPILER_RT_HAS_FLOAT16
