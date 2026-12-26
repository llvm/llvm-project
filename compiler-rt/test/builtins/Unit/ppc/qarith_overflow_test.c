// REQUIRES: target-is-powerpc64le
// RUN: %clang_builtins %s %librt -o %t && %run %t
#include "DD.h"
#include <fenv.h>
#include <stdio.h>

#define DBL_MAX 0x1.fffffffffffffp+1023

long double __gcc_qadd(long double, long double);
long double __gcc_qsub(long double, long double);
long double __gcc_qmul(long double, long double);
long double __gcc_qdiv(long double, long double);

static int check(long double (*op)(long double, long double), double xhi,
                 double xlo, double yhi, double ylo, double hi, double lo) {
  const DD x = {.hi = xhi, .lo = xlo}, y = {.hi = yhi, .lo = ylo};
  feclearexcept(FE_INVALID);
  const DD r = {.ld = op(x.ld, y.ld)};
  if (r.hi == hi && r.lo == lo && !fetestexcept(FE_INVALID))
    return 0;
  printf("(%a, %a) op (%a, %a) = (%a, %a), expected (%a, %a)%s\n", xhi, xlo,
         yhi, ylo, r.hi, r.lo, hi, lo,
         fetestexcept(FE_INVALID) ? ", raised FE_INVALID" : "");
  return 1;
}

int main(void) {
  const double inf = __builtin_inf();
  int failed = 0;

  // Finite results with intermediates that overflow.
  failed |= check(__gcc_qadd, 0x1.c71c71c71c71cp+1023, -0x1p+970, -DBL_MAX, 0,
                  -0x1.c71c71c71c71cp+1020, 0);
  failed |= check(__gcc_qadd, 0x1p+1023, -0x1p+968, 0x1.fffffffffffffp+1022, 0,
                  DBL_MAX, 0x1.8p+969);
  failed |= check(__gcc_qsub, 0x1p+1023, -0x1p+968, -0x1.fffffffffffffp+1022, 0,
                  DBL_MAX, 0x1.8p+969);
  failed |= check(__gcc_qmul, 0x1p+512, -0x1p+458, 0x1p+512, -0x1p+457, DBL_MAX,
                  0x1p+969);
  failed |=
      check(__gcc_qdiv, DBL_MAX, -0x1.fffffffffffffp+968, 0x1.fffffffffffffp-1,
            0x1.fffffffffffffp-55, DBL_MAX, 0x1.0000000000001p+969);

  // Infinite results have a zero low double and are not invalid.
  failed |= check(__gcc_qadd, DBL_MAX, 0, DBL_MAX, 0, inf, 0);
  failed |=
      check(__gcc_qmul, DBL_MAX, 0x1.fffffffffffffp+969, 1, 0x1p-60, inf, 0);
  failed |=
      check(__gcc_qdiv, DBL_MAX, 0x1.fffffffffffffp+969, 1, -0x1p-60, inf, 0);

  return failed;
}
