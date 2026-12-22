// REQUIRES: target-is-powerpc64le
// RUN: %clang_builtins %s %librt -o %t && %run %t
#include "DD.h"
#include <stdio.h>

long double __gcc_qdiv(long double, long double);

int main(void) {
  const DD x = {.hi = -0x1.d158p-1057}, y = {.hi = -0x1.336bea4711ap-1029};
  const DD q = {.ld = __gcc_qdiv(x.ld, y.ld)};
  if (q.hi == 0x1.8381cabc7eefdp-28 && q.lo == 0x1.21e1378892202p-82)
    return 0;
  printf("%a / %a = (%a, %a)\n", x.hi, y.hi, q.hi, q.lo);
  return 1;
}
