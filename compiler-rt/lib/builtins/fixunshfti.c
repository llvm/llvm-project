//===-- fixunshfti.c - Implement __fixunshfti -----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "int_lib.h"

#if defined(CRT_HAS_128BIT) && defined(COMPILER_RT_HAS_FLOAT16)
#include <string.h>

COMPILER_RT_ABI tu_int __fixunshfti(_Float16 a) {
  uint16_t aRep;
  memcpy(&aRep, &a, sizeof(aRep));
  const uint16_t aAbs = aRep & 0x7fffU;
  const int exponent = (int)(aAbs >> 10) - 15;
  const uint32_t significand = (aAbs & 0x03ffU) | 0x0400U;

  if ((aRep & 0x8000U) != 0 || exponent < 0)
    return 0;

  if (aAbs >= 0x7c00U)
    return ~(tu_int)0;

  if (exponent < 10)
    return (tu_int)(significand >> (10 - exponent));
  return (tu_int)(significand << (exponent - 10));
}

#endif // CRT_HAS_128BIT && COMPILER_RT_HAS_FLOAT16
