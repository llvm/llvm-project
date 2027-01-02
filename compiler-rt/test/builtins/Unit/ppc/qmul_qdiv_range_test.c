// REQUIRES: target-is-powerpc64le
// RUN: %clang_builtins %s %librt -o %t && %run %t
#include "DD.h"
#include <stdio.h>

long double __gcc_qmul(long double, long double);
long double __gcc_qdiv(long double, long double);

static int check(long double result, double hi, double lo) {
  const DD r = {.ld = result};
  if (r.hi == hi && r.lo == lo)
    return 0;
  printf("got (%a, %a), expected (%a, %a)\n", r.hi, r.lo, hi, lo);
  return 1;
}

int main(void) {
  const DD max = {.hi = 0x1.fffffffffffffp+1023}, three = {.hi = 3.0};
  const DD a = {.hi = 0x1.ep-1047}, b = {.hi = 0x1.ep-29};
  const DD c = {.hi = 0x1.efb6f8de4ab47p-510},
           d = {.hi = 0x1.b339a9ddcc6f8p-500};
  int failed = 0;

  failed |= check(__gcc_qdiv(max.ld, three.ld), 0x1.5555555555555p+1022,
                  -0x1.5555555555555p+968);
  failed |= check(__gcc_qmul(a.ld, b.ld), 0x1p-1074, 0.0);
  failed |= check(__gcc_qmul(c.ld, d.ld), 0x1.a561c8c634c64p-1009, 0xa37p-1074);

  return failed;
}
