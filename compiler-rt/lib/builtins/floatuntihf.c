//===-- floatuntihf.c - Implement __floatuntihf ---------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "int_lib.h"

#if defined(CRT_HAS_128BIT) && defined(COMPILER_RT_HAS_FLOAT16)

COMPILER_RT_ABI _Float16 __floatuntihf(tu_int a) {
  uint32_t v = (a >= 65536U) ? 65536U : (uint32_t)a;
  volatile float f = (float)v;
  return (_Float16)f;
}

#endif // CRT_HAS_128BIT && COMPILER_RT_HAS_FLOAT16
