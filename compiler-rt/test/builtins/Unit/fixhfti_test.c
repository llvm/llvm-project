// RUN: %clang_builtins %s %librt -o %t && %run %t
// REQUIRES: librt_has_fixhfti
// REQUIRES: int128

#include "int_lib.h"
#include <stdio.h>

#if defined(CRT_HAS_128BIT) && defined(COMPILER_RT_HAS_FLOAT16)

#include "fp_test.h"

COMPILER_RT_ABI ti_int __fixhfti(_Float16 a);
COMPILER_RT_ABI ti_int __fixsfti(float a);

static int test__fixhfti(_Float16 a, ti_int expected) {
  ti_int x = __fixhfti(a);
  if (x != expected) {
    twords xt, expectedt;
    xt.all = x;
    expectedt.all = expected;
    printf("error in __fixhfti(0x%.4x) = 0x%.16llX%.16llX, expected "
           "0x%.16llX%.16llX\n",
           toRep16(a), (unsigned long long)xt.s.high,
           (unsigned long long)xt.s.low, (unsigned long long)expectedt.s.high,
           (unsigned long long)expectedt.s.low);
    return 1;
  }
  return 0;
}

#endif

int main(void) {
#if defined(CRT_HAS_128BIT) && defined(COMPILER_RT_HAS_FLOAT16)
  const ti_int fixint_max = (ti_int)((~(tu_int)0) / 2);
  const ti_int fixint_min = -fixint_max - 1;

  if (test__fixhfti(fromRep16(0x0000U), 0))
    return 1;
  if (test__fixhfti(fromRep16(0x8000U), 0))
    return 1;
  if (test__fixhfti(fromRep16(0x3bffU), 0)) // < 1.0
    return 1;
  if (test__fixhfti(fromRep16(0x3c00U), 1)) // 1.0
    return 1;
  if (test__fixhfti(fromRep16(0xbc00U), -1)) // -1.0
    return 1;
  if (test__fixhfti(fromRep16(0x7bffU), 65504)) // max finite
    return 1;
  if (test__fixhfti(fromRep16(0xfbffU), -65504)) // min finite
    return 1;
  if (test__fixhfti(makeInf16(), fixint_max))
    return 1;
  if (test__fixhfti(-makeInf16(), fixint_min))
    return 1;
  if (test__fixhfti(makeQNaN16(), fixint_max))
    return 1;

  // Exhaustively verify all 65,536 binary16 encodings against __fixsfti.
  for (uint32_t rep = 0; rep <= 0xffffU; ++rep) {
    _Float16 h = fromRep16((uint16_t)rep);
    if (test__fixhfti(h, __fixsfti((float)h)))
      return 1;
  }
#else
  printf("skipped\n");
#endif
  return 0;
}
