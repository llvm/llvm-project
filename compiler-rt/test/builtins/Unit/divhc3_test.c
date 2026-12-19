// RUN: %clang_builtins %s %librt -o %t && %run %t
// REQUIRES: librt_has_divhc3
// REQUIRES: c99-complex

#include "int_lib.h"
#include <complex.h>
#include <math.h>
#include <stdio.h>

#if defined(COMPILER_RT_HAS_FLOAT16)

#include "fp_test.h"

COMPILER_RT_ABI Hcomplex __divhc3(_Float16 __a, _Float16 __b, _Float16 __c,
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
  Hcomplex r = __divhc3(a, b, c, d);
  int got = classify(r);
  if (got != expected) {
    printf("error in __divhc3(%g, %g, %g, %g) = (%g, %g), class %d != %d\n",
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
  // Exact finite quotient: (-5 + 10i) / (1 + 2i) = 3 + 4i
  Hcomplex q = __divhc3(-5.0F16, 10.0F16, 1.0F16, 2.0F16);
  if (COMPLEX_REAL(q) != 3.0F16 || COMPLEX_IMAGINARY(q) != 4.0F16) {
    printf("error: (-5+10i)/(1+2i) = (%g, %g)\n", (double)COMPLEX_REAL(q),
           (double)COMPLEX_IMAGINARY(q));
    return 1;
  }

  // Overflow avoidance: (65504 + 65504i) / (65504 + 65504i) = 1 + 0i
  Hcomplex qbig = __divhc3(65504.0F16, 65504.0F16, 65504.0F16, 65504.0F16);
  if (COMPLEX_REAL(qbig) != 1.0F16 || COMPLEX_IMAGINARY(qbig) != 0.0F16) {
    printf("error: (65504+65504i)/(65504+65504i) = (%g, %g)\n",
           (double)COMPLEX_REAL(qbig), (double)COMPLEX_IMAGINARY(qbig));
    return 1;
  }

  // Subnormal underflow avoidance: (2^-24 + 2^-24 i) / (2^-24 + 2^-24 i) = 1 + 0i
  _Float16 tiny = fromRep16(0x0001U);
  Hcomplex qtiny = __divhc3(tiny, tiny, tiny, tiny);
  if (COMPLEX_REAL(qtiny) != 1.0F16 || COMPLEX_IMAGINARY(qtiny) != 0.0F16) {
    printf("error: (tiny+tiny*i)/(tiny+tiny*i) = (%g, %g)\n",
           (double)COMPLEX_REAL(qtiny), (double)COMPLEX_IMAGINARY(qtiny));
    return 1;
  }

  _Float16 z = 0.0F16;
  _Float16 one = 1.0F16;
  _Float16 pinf = (_Float16)INFINITY;
  _Float16 qnan = (_Float16)NAN;

  // C99 Annex G classification checks
  if (test_class(one, one, z, z, inf))
    return 1;
  if (test_class(z, z, z, z, NaN))
    return 1;
  if (test_class(one, one, pinf, z, zero))
    return 1;
  if (test_class(one, one, pinf, qnan, zero))
    return 1;
  if (test_class(pinf, one, one, one, inf))
    return 1;
  if (test_class(pinf, qnan, one, one, inf))
    return 1;
  if (test_class(pinf, one, pinf, one, NaN))
    return 1;
  if (test_class(qnan, qnan, one, one, NaN))
    return 1;
#else
  printf("skipped\n");
#endif
  return 0;
}
