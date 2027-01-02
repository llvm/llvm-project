// REQUIRES: target-is-powerpc64le
// RUN: %clang_builtins %s %librt -o %t && %run %t
#include "DD.h"
#include <stdio.h>

int64_t __fixtfdi(long double);
uint64_t __fixunstfdi(long double);
__uint128_t __fixunstfti(long double);

#define CHECK(FN, HI, LO, EXPECTED)                                            \
  do {                                                                         \
    const DD x = {.hi = HI, .lo = LO};                                         \
    if (FN(x.ld) != EXPECTED) {                                                \
      printf(#FN "(%a, %a) != " #EXPECTED "\n", x.hi, x.lo);                   \
      failed = 1;                                                              \
    }                                                                          \
  } while (0)

int main(void) {
  int failed = 0;

  // The high double is just out of range, and the low one decides.
  CHECK(__fixtfdi, 0x1p+63, -1.5, INT64_MAX - 1);
  CHECK(__fixtfdi, 0x1p+63, 0.0, INT64_MAX);
  CHECK(__fixtfdi, -0x1p+63, 0.5, INT64_MIN + 1);
  CHECK(__fixunstfdi, 0x1p+64, -1.5, UINT64_MAX - 1);
  CHECK(__fixunstfdi, 0x1p+64, 0.0, UINT64_MAX);
  CHECK(__fixunstfti, 0x1p+128, -1.5, ~(__uint128_t)1);
  CHECK(__fixunstfti, 0x1p+128, 0.0, ~(__uint128_t)0);

  // The low double is far below the high one.
  CHECK(__fixtfdi, 1000000.0, 0x1p-120, 1000000);
  CHECK(__fixtfdi, -1000000.0, 0x1p-120, -999999);
  CHECK(__fixunstfdi, 1000000.0, 0x1p-121, 1000000);
  CHECK(__fixunstfdi, 1.5, -0x1p-60, 1);

  return failed;
}
