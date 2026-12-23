#ifndef COMPILERRT_DD_HEADER
#define COMPILERRT_DD_HEADER

#include "../int_lib.h"
#include "../int_math.h"

typedef union {
  long double ld;
  struct {
    double hi;
    double lo;
  } s;
} DD;

typedef union {
  double d;
  uint64_t x;
} doublebits;

// Returns x * y - z, rounded once. __builtin_fma can become a call to fma, as
// on AIX, where it may set errno.
static __inline ALWAYS_INLINE double fmsub(double x, double y, double z) {
  double result;
  __asm__("fmsub %0, %1, %2, %3" : "=d"(result) : "d"(x), "d"(y), "d"(z));
  return result;
}

static __inline ALWAYS_INLINE double local_fabs(double x) {
  doublebits result = {.d = x};
  result.x &= UINT64_C(0x7fffffffffffffff);
  return result.d;
}

// Returns x, or the largest finite value of its sign if x is infinite. What
// this leaves out of a sum or product ends up in the error term, so the result
// is infinite only if it really overflows.
static __inline ALWAYS_INLINE double saturate(double x) {
  return x > DBL_MAX ? DBL_MAX : x < -DBL_MAX ? -DBL_MAX : x;
}

long double __gcc_qadd(long double, long double);
long double __gcc_qsub(long double, long double);
long double __gcc_qmul(long double, long double);
long double __gcc_qdiv(long double, long double);

#endif // COMPILERRT_DD_HEADER
