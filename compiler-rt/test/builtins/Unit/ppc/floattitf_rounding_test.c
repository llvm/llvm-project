// REQUIRES: target-is-powerpc64le
// RUN: %clang_builtins %s %librt -o %t && %run %t
#include "DD.h"
#include <stdio.h>

long double __floattitf(__int128_t);

static int check(__int128_t x, double hi, double lo) {
  const DD result = {.ld = __floattitf(x)};
  if (result.hi == hi && result.lo == lo)
    return 0;
  printf("got (%a, %a), expected (%a, %a)\n", result.hi, result.lo, hi, lo);
  return 1;
}

int main(void) {
  const __int128_t one = 1;
  int failed = 0;

  // This must not exceed the conversion of -2^117 - 1024.
  failed |= check(-(one << 117) - 1025, -0x1p+117, -0x1.004p+10);
  // The low double rounds to half an ulp of the high one.
  failed |= check((one << 108) + (one << 55) + 1, 0x1p+108, 0x1p+55);
  // INT128_MAX, whose high double is out of range.
  failed |= check(~(one << 127), 0x1p+127, -1.0);

  return failed;
}
