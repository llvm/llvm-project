// RUN: %clang_builtins %s %librt -o %t && %run %t
// REQUIRES: librt_has_mulhc3
// REQUIRES: c99-complex

#include "int_lib.h"
#include <complex.h>
#include <math.h>
#include <stdio.h>

#if defined(COMPILER_RT_HAS_FLOAT16)

COMPILER_RT_ABI Hcomplex __mulhc3(_Float16 __a, _Float16 __b, _Float16 __c,
                                  _Float16 __d);

enum { zero, non_zero, inf, NaN, non_zero_nan };

static int classify(Hcomplex x) {
  float re = (float)COMPLEX_REAL(x);
  float im = (float)COMPLEX_IMAGINARY(x);
  if (re == 0.0f && im == 0.0f)
    return zero;
  if (isinf(re) || isinf(im))
    return inf;
  if (isnan(re) && isnan(im))
    return NaN;
  if (isnan(re))
    return im == 0.0f ? NaN : non_zero_nan;
  if (isnan(im))
    return re == 0.0f ? NaN : non_zero_nan;
  return non_zero;
}

static int test_class(_Float16 a, _Float16 b, _Float16 c, _Float16 d,
                      int expected) {
  Hcomplex r = __mulhc3(a, b, c, d);
  int got = classify(r);
  if (got != expected) {
    printf("error in __mulhc3(%g, %g, %g, %g) = (%g, %g), class %d != %d\n",
           (double)a, (double)b, (double)c, (double)d,
           (double)COMPLEX_REAL(r), (double)COMPLEX_IMAGINARY(r), got,
           expected);
    return 1;
  }
  return 0;
}

#endif

int main(void) {
#if defined(COMPILER_RT_HAS_FLOAT16)
  // Exact finite product: (3 + 4i) * (1 + 2i) = -5 + 10i
  Hcomplex p = __mulhc3(3.0F16, 4.0F16, 1.0F16, 2.0F16);
  if (COMPLEX_REAL(p) != -5.0F16 || COMPLEX_IMAGINARY(p) != 10.0F16) {
    printf("error: (3+4i)*(1+2i) = (%g, %g)\n", (double)COMPLEX_REAL(p),
           (double)COMPLEX_IMAGINARY(p));
    return 1;
  }

  _Float16 z = 0.0F16;
  _Float16 one = 1.0F16;
  _Float16 pinf = (_Float16)INFINITY;
  _Float16 qnan = (_Float16)NAN;

  // C99 Annex G classification checks
  if (test_class(z, z, z, z, zero))
    return 1;
  if (test_class(z, z, one, one, zero))
    return 1;
  if (test_class(one, one, z, z, zero))
    return 1;
  if (test_class(z, z, pinf, z, NaN))
    return 1;
  if (test_class(pinf, z, z, z, NaN))
    return 1;
  if (test_class(one, one, pinf, qnan, inf))
    return 1;
  if (test_class(pinf, qnan, one, one, inf))
    return 1;
  if (test_class(pinf, qnan, pinf, one, inf))
    return 1;
  if (test_class(qnan, qnan, one, one, NaN))
    return 1;
  if (test_class(one, one, qnan, qnan, NaN))
    return 1;
#else
  printf("skipped\n");
#endif
  return 0;
}
