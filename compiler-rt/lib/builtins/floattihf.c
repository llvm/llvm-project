//===-- floattihf.c - Implement __floattihf -------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "int_lib.h"

#if defined(CRT_HAS_128BIT) && defined(COMPILER_RT_HAS_FLOAT16)

// Every integer in [-65535, 65535] is exactly representable in binary32
// (24-bit significand), so narrowing via float incurs no double rounding and
// preserves IEEE-754 rounding modes and exception flags. Values with
// |a| >= 65536 exceed the maximum finite binary16 value (65504) and produce
// the same result and flags as converting +-65536.
COMPILER_RT_ABI _Float16 __floattihf(ti_int a) {
  int32_t v;
  if (a >= 65536)
    v = 65536;
  else if (a <= -65536)
    v = -65536;
  else
    v = (int32_t)a;
  volatile float f = (float)v;
  return (_Float16)f;
}

#endif // CRT_HAS_128BIT && COMPILER_RT_HAS_FLOAT16
