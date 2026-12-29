// RUN: %clang_builtins %s %librt -o %t && %run %t
// REQUIRES: librt_has_floatuntihf
// REQUIRES: int128

#include "int_lib.h"
#include <stdio.h>

#if defined(CRT_HAS_128BIT) && defined(COMPILER_RT_HAS_FLOAT16)

#include "fp_test.h"

COMPILER_RT_ABI _Float16 __floatuntihf(tu_int a);

static int test__floatuntihf(tu_int a, uint16_t expectedRep) {
  _Float16 x = __floatuntihf(a);
  if (compareResultH(x, expectedRep)) {
    utwords at;
    at.all = a;
    printf(
        "error in __floatuntihf(0x%.16llX%.16llX) = 0x%.4x, expected 0x%.4x\n",
        (unsigned long long)at.s.high, (unsigned long long)at.s.low, toRep16(x),
        expectedRep);
    return 1;
  }
  return 0;
}

#endif

int main(void) {
#if defined(CRT_HAS_128BIT) && defined(COMPILER_RT_HAS_FLOAT16)
  if (test__floatuntihf(0, 0x0000U))
    return 1;
  if (test__floatuntihf(1, 0x3c00U))
    return 1;
  if (test__floatuntihf(65504, 0x7bffU))
    return 1;
  if (test__floatuntihf(65519, 0x7bffU))
    return 1;
  if (test__floatuntihf(65520, 0x7c00U))
    return 1;
  if (test__floatuntihf(~(tu_int)0, 0x7c00U))
    return 1;
  if (test__floatuntihf((tu_int)1 << 100, 0x7c00U))
    return 1;

  for (uint32_t v = 0; v <= 70000; ++v) {
    volatile float fv = (float)v;
    _Float16 exp = (_Float16)fv;
    if (test__floatuntihf((tu_int)v, toRep16(exp)))
      return 1;
  }
#else
  printf("skipped\n");
#endif
  return 0;
}
