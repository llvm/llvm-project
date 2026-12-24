// RUN: %clang_builtins %s %librt -o %t && %run %t
// REQUIRES: librt_has_floattihf
// REQUIRES: int128

#include "int_lib.h"
#include <stdio.h>

#if defined(CRT_HAS_128BIT) && defined(COMPILER_RT_HAS_FLOAT16)

#include "fp_test.h"

COMPILER_RT_ABI _Float16 __floattihf(ti_int a);

static int test__floattihf(ti_int a, uint16_t expectedRep) {
  _Float16 x = __floattihf(a);
  if (compareResultH(x, expectedRep)) {
    twords at;
    at.all = a;
    printf("error in __floattihf(0x%.16llX%.16llX) = 0x%.4x, expected 0x%.4x\n",
           (unsigned long long)at.s.high, (unsigned long long)at.s.low,
           toRep16(x), expectedRep);
    return 1;
  }
  return 0;
}

#endif

int main(void) {
#if defined(CRT_HAS_128BIT) && defined(COMPILER_RT_HAS_FLOAT16)
  const ti_int max_ti = (ti_int)((~(tu_int)0) >> 1);
  const ti_int min_ti = -max_ti - 1;

  if (test__floattihf(0, 0x0000U))
    return 1;
  if (test__floattihf(1, 0x3c00U))
    return 1;
  if (test__floattihf(-1, 0xbc00U))
    return 1;
  if (test__floattihf(65504, 0x7bffU))
    return 1;
  if (test__floattihf(65519, 0x7bffU)) // rounds down to 65504
    return 1;
  if (test__floattihf(65520, 0x7c00U)) // ties-to-even -> +Inf
    return 1;
  if (test__floattihf(-65504, 0xfbffU))
    return 1;
  if (test__floattihf(-65519, 0xfbffU))
    return 1;
  if (test__floattihf(-65520, 0xfc00U)) // ties-to-even -> -Inf
    return 1;
  if (test__floattihf(max_ti, 0x7c00U))
    return 1;
  if (test__floattihf(min_ti, 0xfc00U))
    return 1;
  if (test__floattihf(make_ti(0x100000000LL, 0), 0x7c00U))
    return 1;
  if (test__floattihf(-make_ti(0x100000000LL, 0), 0xfc00U))
    return 1;

  for (int32_t v = -70000; v <= 70000; ++v) {
    volatile float fv = (float)v;
    _Float16 exp = (_Float16)fv;
    if (test__floattihf((ti_int)v, toRep16(exp)))
      return 1;
  }
#else
  printf("skipped\n");
#endif
  return 0;
}
