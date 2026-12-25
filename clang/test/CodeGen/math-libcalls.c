// RUN: %clang_cc1 -triple x86_64-unknown-unknown -Wno-implicit-function-declaration -w -o - -emit-llvm %s | FileCheck %s --check-prefixes=COMMON,NO__ERRNO
// RUN: %clang_cc1 -triple x86_64-unknown-unknown -Wno-implicit-function-declaration -w -o - -emit-llvm -fmath-errno %s | FileCheck %s --check-prefixes=COMMON,HAS_ERRNO
// RUN: %clang_cc1 -triple x86_64-unknown-unknown -Wno-implicit-function-declaration -w -o - -emit-llvm -disable-llvm-passes -O2 %s | FileCheck %s --check-prefixes=COMMON,NO__ERRNO
// RUN: %clang_cc1 -triple x86_64-unknown-unknown -Wno-implicit-function-declaration -w -o - -emit-llvm -disable-llvm-passes -O2 -fmath-errno %s | FileCheck %s --check-prefixes=COMMON,HAS_ERRNO
// RUN: %clang_cc1 -triple x86_64-unknown-unknown -Wno-implicit-function-declaration -w -o - -emit-llvm -ffp-exception-behavior=maytrap %s | FileCheck %s --check-prefixes=COMMON,HAS_MAYTRAP
// RUN: %clang_cc1 -triple x86_64-unknown-unknown-gnu -Wno-implicit-function-declaration -w -o - -emit-llvm -fmath-errno %s | FileCheck %s --check-prefix=HAS_ERRNO_GNU
// RUN: %clang_cc1 -triple x86_64-unknown-windows-msvc -Wno-implicit-function-declaration -w -o - -emit-llvm -fmath-errno %s | FileCheck %s --check-prefix=HAS_ERRNO_WIN

// Test attributes and builtin codegen of math library calls.

void foo(double *d, float f, float *fp, long double *l, int *i, const char *c) {
  f = fmod(f,f);     f = fmodf(f,f);    f = fmodl(f,f);

  // NO__ERRNO: frem double
  // NO__ERRNO: frem float
  // NO__ERRNO: frem x86_fp80
  // HAS_ERRNO: call double @fmod({{.*}}) [[NOT_READNONE:#[0-9]+]]
  // HAS_ERRNO: call float @fmodf({{.*}}) [[NOT_READNONE]]
  // HAS_ERRNO: call x86_fp80 @fmodl({{.*}}) [[NOT_READNONE]]
  // HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.frem.f64(
  // HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.frem.f32(
  // HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.frem.f80(

  atan2(f,f);    atan2f(f,f) ;  atan2l(f, f);

  // NO__ERRNO: call {{.*}}@llvm.atan2.f64(
  // NO__ERRNO: call {{.*}}@llvm.atan2.f32(
  // NO__ERRNO: call {{.*}}@llvm.atan2.f80(
  // HAS_ERRNO: call double @atan2({{.*}}) [[NOT_READNONE]]
  // HAS_ERRNO: call float @atan2f({{.*}}) [[NOT_READNONE]]
  // HAS_ERRNO: call x86_fp80 @atan2l({{.*}}) [[NOT_READNONE]]
  // HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.atan2.f64(
  // HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.atan2.f32(
  // HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.atan2.f80(

  copysign(f,f); copysignf(f,f);copysignl(f,f);

  // NO__ERRNO: call {{.*}}@llvm.copysign.f64(
  // NO__ERRNO: call {{.*}}@llvm.copysign.f32(
  // NO__ERRNO: call {{.*}}@llvm.copysign.f80(
  // HAS_ERRNO: call {{.*}}@llvm.copysign.f64(
  // HAS_ERRNO: call {{.*}}@llvm.copysign.f32(
  // HAS_ERRNO: call {{.*}}@llvm.copysign.f80(
  // HAS_MAYTRAP: call {{.*}}@llvm.copysign.f64(
  // HAS_MAYTRAP: call {{.*}}@llvm.copysign.f32(
  // HAS_MAYTRAP: call {{.*}}@llvm.copysign.f80(

  fabs(f);       fabsf(f);      fabsl(f);

  // NO__ERRNO: call {{.*}}@llvm.fabs.f64(
  // NO__ERRNO: call {{.*}}@llvm.fabs.f32(
  // NO__ERRNO: call {{.*}}@llvm.fabs.f80(
  // HAS_ERRNO: call {{.*}}@llvm.fabs.f64(
  // HAS_ERRNO: call {{.*}}@llvm.fabs.f32(
  // HAS_ERRNO: call {{.*}}@llvm.fabs.f80(
  // HAS_MAYTRAP: call {{.*}}@llvm.fabs.f64(
  // HAS_MAYTRAP: call {{.*}}@llvm.fabs.f32(
  // HAS_MAYTRAP: call {{.*}}@llvm.fabs.f80(

  frexp(f,i);    frexpf(f,i);   frexpl(f,i);

  // NO__ERRNO: call double @frexp({{.*}}) [[NOT_READNONE:#[0-9]+]]
  // NO__ERRNO: call float @frexpf({{.*}}) [[NOT_READNONE]]
  // NO__ERRNO: call x86_fp80 @frexpl({{.*}}) [[NOT_READNONE]]
  // HAS_ERRNO: call double @frexp({{.*}}) [[NOT_READNONE]]
  // HAS_ERRNO: call float @frexpf({{.*}}) [[NOT_READNONE]]
  // HAS_ERRNO: call x86_fp80 @frexpl({{.*}}) [[NOT_READNONE]]
  // HAS_MAYTRAP: call double @frexp({{.*}}) [[NOT_READNONE:#[0-9]+]]
  // HAS_MAYTRAP: call float @frexpf({{.*}}) [[NOT_READNONE]]
  // HAS_MAYTRAP: call x86_fp80 @frexpl({{.*}}) [[NOT_READNONE]]

  ldexp(f,f);    ldexpf(f,f);   ldexpl(f,f);

  // NO__ERRNO: call double @ldexp({{.*}}) [[READNONE:#[0-9]+]]
  // NO__ERRNO: call float @ldexpf({{.*}}) [[READNONE]]
  // NO__ERRNO: call x86_fp80 @ldexpl({{.*}}) [[READNONE]]
  // HAS_ERRNO: call double @ldexp({{.*}}) [[NOT_READNONE]]
  // HAS_ERRNO: call float @ldexpf({{.*}}) [[NOT_READNONE]]
  // HAS_ERRNO: call x86_fp80 @ldexpl({{.*}}) [[NOT_READNONE]]
  // HAS_MAYTRAP: call double @ldexp({{.*}}) [[NOT_READNONE]]
  // HAS_MAYTRAP: call float @ldexpf({{.*}}) [[NOT_READNONE]]
  // HAS_MAYTRAP: call x86_fp80 @ldexpl({{.*}}) [[NOT_READNONE]]

  modf(f,d);       modff(f,fp);      modfl(f,l);

  // NO__ERRNO: call {{.*}}@llvm.modf.f64(
  // NO__ERRNO: call {{.*}}@llvm.modf.f32(
  // NO__ERRNO: call {{.*}}@llvm.modf.f80(
  // HAS_ERRNO: call {{.*}}@llvm.modf.f64(
  // HAS_ERRNO: call {{.*}}@llvm.modf.f32(
  // HAS_ERRNO: call {{.*}}@llvm.modf.f80(
  // HAS_MAYTRAP: call double @modf({{.*}}) [[NOT_READNONE]]
  // HAS_MAYTRAP: call float @modff({{.*}}) [[NOT_READNONE]]
  // HAS_MAYTRAP: call x86_fp80 @modfl({{.*}}) [[NOT_READNONE]]

  nan(c);        nanf(c);       nanl(c);

// NO__ERRNO: call double @nan({{.*}}) [[READONLY:#[0-9]+]]
// NO__ERRNO: call float @nanf({{.*}}) [[READONLY]]
// NO__ERRNO: call x86_fp80 @nanl({{.*}}) [[READONLY]]
// HAS_ERRNO: call double @nan({{.*}}) [[READONLY:#[0-9]+]]
// HAS_ERRNO: call float @nanf({{.*}}) [[READONLY]]
// HAS_ERRNO: call x86_fp80 @nanl({{.*}}) [[READONLY]]
// HAS_MAYTRAP: call double @nan({{.*}}) [[READONLY:#[0-9]+]]
// HAS_MAYTRAP: call float @nanf({{.*}}) [[READONLY]]
// HAS_MAYTRAP: call x86_fp80 @nanl({{.*}}) [[READONLY]]

  pow(f,f);        powf(f,f);       powl(f,f);

// NO__ERRNO: call {{.*}}@llvm.pow.f64(
// NO__ERRNO: call {{.*}}@llvm.pow.f32(
// NO__ERRNO: call {{.*}}@llvm.pow.f80(
// HAS_ERRNO: call double @pow({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @powf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @powl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.pow.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.pow.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.pow.f80(


  /* math */
  acos(f);       acosf(f);      acosl(f);

// NO__ERRNO: call {{.*}}@llvm.acos.f64(
// NO__ERRNO: call {{.*}}@llvm.acos.f32(
// NO__ERRNO: call {{.*}}@llvm.acos.f80(
// HAS_ERRNO: call double @acos({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @acosf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @acosl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.acos.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.acos.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.acos.f80(


  acosh(f);      acoshf(f);     acoshl(f);

// NO__ERRNO: call double @acosh({{.*}}) [[READNONE]]
// NO__ERRNO: call float @acoshf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @acoshl({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @acosh({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @acoshf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @acoshl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call double @acosh({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call float @acoshf({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call x86_fp80 @acoshl({{.*}}) [[NOT_READNONE]]

  asin(f);       asinf(f);      asinl(f);

// NO__ERRNO: call {{.*}}@llvm.asin.f64(
// NO__ERRNO: call {{.*}}@llvm.asin.f32(
// NO__ERRNO: call {{.*}}@llvm.asin.f80(
// HAS_ERRNO: call double @asin({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @asinf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @asinl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.asin.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.asin.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.asin.f80(

  asinh(f);      asinhf(f);     asinhl(f);

// NO__ERRNO: call double @asinh({{.*}}) [[READNONE]]
// NO__ERRNO: call float @asinhf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @asinhl({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @asinh({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @asinhf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @asinhl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call double @asinh({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call float @asinhf({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call x86_fp80 @asinhl({{.*}}) [[NOT_READNONE]]

  atan(f);       atanf(f);      atanl(f);

// NO__ERRNO: call {{.*}}@llvm.atan.f64(
// NO__ERRNO: call {{.*}}@llvm.atan.f32(
// NO__ERRNO: call {{.*}}@llvm.atan.f80(
// HAS_ERRNO: call double @atan({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @atanf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @atanl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.atan.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.atan.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.atan.f80(

  atanh(f);      atanhf(f);     atanhl(f);

// NO__ERRNO: call double @atanh({{.*}}) [[READNONE]]
// NO__ERRNO: call float @atanhf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @atanhl({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @atanh({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @atanhf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @atanhl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call double @atanh({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call float @atanhf({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call x86_fp80 @atanhl({{.*}}) [[NOT_READNONE]]

  cbrt(f);       cbrtf(f);      cbrtl(f);

// NO__ERRNO: call double @cbrt({{.*}}) [[READNONE]]
// NO__ERRNO: call float @cbrtf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @cbrtl({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @cbrt({{.*}}) [[READNONE:#[0-9]+]]
// HAS_ERRNO: call float @cbrtf({{.*}}) [[READNONE]]
// HAS_ERRNO: call x86_fp80 @cbrtl({{.*}}) [[READNONE]]
// HAS_MAYTRAP: call double @cbrt({{.*}}) [[READNONE:#[0-9]+]]
// HAS_MAYTRAP: call float @cbrtf({{.*}}) [[READNONE]]
// HAS_MAYTRAP: call x86_fp80 @cbrtl({{.*}}) [[READNONE]]

  ceil(f);       ceilf(f);      ceill(f);

// NO__ERRNO: call {{.*}}@llvm.ceil.f64(
// NO__ERRNO: call {{.*}}@llvm.ceil.f32(
// NO__ERRNO: call {{.*}}@llvm.ceil.f80(
// HAS_ERRNO: call {{.*}}@llvm.ceil.f64(
// HAS_ERRNO: call {{.*}}@llvm.ceil.f32(
// HAS_ERRNO: call {{.*}}@llvm.ceil.f80(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.ceil.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.ceil.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.ceil.f80(

  cos(f);        cosf(f);       cosl(f);

// NO__ERRNO: call {{.*}}@llvm.cos.f64(
// NO__ERRNO: call {{.*}}@llvm.cos.f32(
// NO__ERRNO: call {{.*}}@llvm.cos.f80(
// HAS_ERRNO: call double @cos({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @cosf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @cosl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.cos.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.cos.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.cos.f80(

  cosh(f);       coshf(f);      coshl(f);

// NO__ERRNO: call {{.*}}@llvm.cosh.f64(
// NO__ERRNO: call {{.*}}@llvm.cosh.f32(
// NO__ERRNO: call {{.*}}@llvm.cosh.f80(
// HAS_ERRNO: call double @cosh({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @coshf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @coshl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.cosh.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.cosh.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.cosh.f80(

  erf(f);        erff(f);       erfl(f);

// NO__ERRNO: call double @erf({{.*}}) [[READNONE]]
// NO__ERRNO: call float @erff({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @erfl({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @erf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @erff({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @erfl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call double @erf({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call float @erff({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call x86_fp80 @erfl({{.*}}) [[NOT_READNONE]]

  erfc(f);       erfcf(f);      erfcl(f);

// NO__ERRNO: call double @erfc({{.*}}) [[READNONE]]
// NO__ERRNO: call float @erfcf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @erfcl({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @erfc({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @erfcf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @erfcl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call double @erfc({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call float @erfcf({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call x86_fp80 @erfcl({{.*}}) [[NOT_READNONE]]

  exp(f);        expf(f);       expl(f);

// NO__ERRNO: call {{.*}}@llvm.exp.f64(
// NO__ERRNO: call {{.*}}@llvm.exp.f32(
// NO__ERRNO: call {{.*}}@llvm.exp.f80(
// HAS_ERRNO: call double @exp({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @expf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @expl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.exp.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.exp.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.exp.f80(

  exp2(f);       exp2f(f);      exp2l(f);

// NO__ERRNO: call {{.*}}@llvm.exp2.f64(
// NO__ERRNO: call {{.*}}@llvm.exp2.f32(
// NO__ERRNO: call {{.*}}@llvm.exp2.f80(
// HAS_ERRNO: call double @exp2({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @exp2f({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @exp2l({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.exp2.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.exp2.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.exp2.f80(

  expm1(f);      expm1f(f);     expm1l(f);

// NO__ERRNO: call double @expm1({{.*}}) [[READNONE]]
// NO__ERRNO: call float @expm1f({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @expm1l({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @expm1({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @expm1f({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @expm1l({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call double @expm1({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call float @expm1f({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call x86_fp80 @expm1l({{.*}}) [[NOT_READNONE]]

  fdim(f,f);       fdimf(f,f);      fdiml(f,f);

// NO__ERRNO: call double @fdim({{.*}}) [[READNONE]]
// NO__ERRNO: call float @fdimf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @fdiml({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @fdim({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @fdimf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @fdiml({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call double @fdim({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call float @fdimf({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call x86_fp80 @fdiml({{.*}}) [[NOT_READNONE]]

  floor(f);      floorf(f);     floorl(f);

// NO__ERRNO: call {{.*}}@llvm.floor.f64(
// NO__ERRNO: call {{.*}}@llvm.floor.f32(
// NO__ERRNO: call {{.*}}@llvm.floor.f80(
// HAS_ERRNO: call {{.*}}@llvm.floor.f64(
// HAS_ERRNO: call {{.*}}@llvm.floor.f32(
// HAS_ERRNO: call {{.*}}@llvm.floor.f80(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.floor.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.floor.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.floor.f80(

  fma(f,f,f);        fmaf(f,f,f);       fmal(f,f,f);

// NO__ERRNO: call {{.*}}@llvm.fma.f64(
// NO__ERRNO: call {{.*}}@llvm.fma.f32(
// NO__ERRNO: call {{.*}}@llvm.fma.f80(
// HAS_ERRNO: call double @fma({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @fmaf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @fmal({{.*}}) [[NOT_READNONE]]

// On GNU or Win, fma never sets errno, so we can convert to the intrinsic.

// HAS_ERRNO_GNU: call {{.*}}@llvm.fma.f64(
// HAS_ERRNO_GNU: call {{.*}}@llvm.fma.f32(
// HAS_ERRNO_GNU: call {{.*}}@llvm.fma.f80(

// HAS_ERRNO_WIN: call {{.*}}@llvm.fma.f64(
// HAS_ERRNO_WIN: call {{.*}}@llvm.fma.f32(
// Long double is just double on win, so no f80 use/declaration.
// HAS_ERRNO_WIN-NOT: call {{.*}}@llvm.fma.f80(

// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.fma.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.fma.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.fma.f80(

  fmax(f,f);       fmaxf(f,f);      fmaxl(f,f);

// NO__ERRNO: call {{.*}}@llvm.maxnum.f64(
// NO__ERRNO: call {{.*}}@llvm.maxnum.f32(
// NO__ERRNO: call {{.*}}@llvm.maxnum.f80(
// HAS_ERRNO: call {{.*}}@llvm.maxnum.f64(
// HAS_ERRNO: call {{.*}}@llvm.maxnum.f32(
// HAS_ERRNO: call {{.*}}@llvm.maxnum.f80(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.maxnum.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.maxnum.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.maxnum.f80(

  fmin(f,f);       fminf(f,f);      fminl(f,f);

// NO__ERRNO: call {{.*}}@llvm.minnum.f64(
// NO__ERRNO: call {{.*}}@llvm.minnum.f32(
// NO__ERRNO: call {{.*}}@llvm.minnum.f80(
// HAS_ERRNO: call {{.*}}@llvm.minnum.f64(
// HAS_ERRNO: call {{.*}}@llvm.minnum.f32(
// HAS_ERRNO: call {{.*}}@llvm.minnum.f80(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.minnum.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.minnum.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.minnum.f80(

  fmaximum_num(*d,*d);       fmaximum_numf(f,f);      fmaximum_numl(*l,*l);

// COMMON: call {{.*}}@llvm.maximumnum.f64(
// COMMON: call {{.*}}@llvm.maximumnum.f32(
// COMMON: call {{.*}}@llvm.maximumnum.f80(

  fminimum_num(*d,*d);       fminimum_numf(f,f);      fminimum_numl(*l,*l);

// COMMON: call {{.*}}@llvm.minimumnum.f64(
// COMMON: call {{.*}}@llvm.minimumnum.f32(
// COMMON: call {{.*}}@llvm.minimumnum.f80(

  hypot(f,f);      hypotf(f,f);     hypotl(f,f);

// NO__ERRNO: call double @hypot({{.*}}) [[READNONE]]
// NO__ERRNO: call float @hypotf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @hypotl({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @hypot({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @hypotf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @hypotl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call double @hypot({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call float @hypotf({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call x86_fp80 @hypotl({{.*}}) [[NOT_READNONE]]

  ilogb(f);      ilogbf(f);     ilogbl(f);

// NO__ERRNO: call i32 @ilogb({{.*}}) [[READNONE]]
// NO__ERRNO: call i32 @ilogbf({{.*}}) [[READNONE]]
// NO__ERRNO: call i32 @ilogbl({{.*}}) [[READNONE]]
// HAS_ERRNO: call i32 @ilogb({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call i32 @ilogbf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call i32 @ilogbl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call i32 @ilogb({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call i32 @ilogbf({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call i32 @ilogbl({{.*}}) [[NOT_READNONE]]

  lgamma(f);     lgammaf(f);    lgammal(f);

// NO__ERRNO: call double @lgamma({{.*}}) [[NOT_READNONE]]
// NO__ERRNO: call float @lgammaf({{.*}}) [[NOT_READNONE]]
// NO__ERRNO: call x86_fp80 @lgammal({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call double @lgamma({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @lgammaf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @lgammal({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call double @lgamma({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call float @lgammaf({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call x86_fp80 @lgammal({{.*}}) [[NOT_READNONE]]

  llrint(f);     llrintf(f);    llrintl(f);

// NO__ERRNO: call {{.*}}@llvm.llrint.i64.f64(
// NO__ERRNO: call {{.*}}@llvm.llrint.i64.f32(
// NO__ERRNO: call {{.*}}@llvm.llrint.i64.f80(
// HAS_ERRNO: call i64 @llrint({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call i64 @llrintf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call i64 @llrintl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.llrint.i64.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.llrint.i64.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.llrint.i64.f80(

  llround(f);    llroundf(f);   llroundl(f);

// NO__ERRNO: call {{.*}}@llvm.llround.i64.f64(
// NO__ERRNO: call {{.*}}@llvm.llround.i64.f32(
// NO__ERRNO: call {{.*}}@llvm.llround.i64.f80(
// HAS_ERRNO: call i64 @llround({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call i64 @llroundf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call i64 @llroundl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.llround.i64.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.llround.i64.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.llround.i64.f80(

  log(f);        logf(f);       logl(f);

// NO__ERRNO: call {{.*}}@llvm.log.f64(
// NO__ERRNO: call {{.*}}@llvm.log.f32(
// NO__ERRNO: call {{.*}}@llvm.log.f80(
// HAS_ERRNO: call double @log({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @logf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @logl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.log.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.log.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.log.f80(

  log10(f);      log10f(f);     log10l(f);

// NO__ERRNO: call {{.*}}@llvm.log10.f64(
// NO__ERRNO: call {{.*}}@llvm.log10.f32(
// NO__ERRNO: call {{.*}}@llvm.log10.f80(
// HAS_ERRNO: call double @log10({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @log10f({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @log10l({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.log10.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.log10.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.log10.f80(

  log1p(f);      log1pf(f);     log1pl(f);

// NO__ERRNO: call double @log1p({{.*}}) [[READNONE]]
// NO__ERRNO: call float @log1pf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @log1pl({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @log1p({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @log1pf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @log1pl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call double @log1p({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call float @log1pf({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call x86_fp80 @log1pl({{.*}}) [[NOT_READNONE]]

  log2(f);       log2f(f);      log2l(f);

// NO__ERRNO: call {{.*}}@llvm.log2.f64(
// NO__ERRNO: call {{.*}}@llvm.log2.f32(
// NO__ERRNO: call {{.*}}@llvm.log2.f80(
// HAS_ERRNO: call double @log2({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @log2f({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @log2l({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.log2.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.log2.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.log2.f80(

  logb(f);       logbf(f);      logbl(f);

// NO__ERRNO: call double @logb({{.*}}) [[READNONE]]
// NO__ERRNO: call float @logbf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @logbl({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @logb({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @logbf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @logbl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call double @logb({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call float @logbf({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call x86_fp80 @logbl({{.*}}) [[NOT_READNONE]]

  lrint(f);      lrintf(f);     lrintl(f);

// NO__ERRNO: call {{.*}}@llvm.lrint.i64.f64(
// NO__ERRNO: call {{.*}}@llvm.lrint.i64.f32(
// NO__ERRNO: call {{.*}}@llvm.lrint.i64.f80(
// HAS_ERRNO: call i64 @lrint({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call i64 @lrintf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call i64 @lrintl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.lrint.i64.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.lrint.i64.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.lrint.i64.f80(

  lround(f);     lroundf(f);    lroundl(f);

// NO__ERRNO: call {{.*}}@llvm.lround.i64.f64(
// NO__ERRNO: call {{.*}}@llvm.lround.i64.f32(
// NO__ERRNO: call {{.*}}@llvm.lround.i64.f80(
// HAS_ERRNO: call i64 @lround({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call i64 @lroundf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call i64 @lroundl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.lround.i64.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.lround.i64.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.lround.i64.f80(

  nearbyint(f);  nearbyintf(f); nearbyintl(f);

// NO__ERRNO: call {{.*}}@llvm.nearbyint.f64(
// NO__ERRNO: call {{.*}}@llvm.nearbyint.f32(
// NO__ERRNO: call {{.*}}@llvm.nearbyint.f80(
// HAS_ERRNO: call {{.*}}@llvm.nearbyint.f64(
// HAS_ERRNO: call {{.*}}@llvm.nearbyint.f32(
// HAS_ERRNO: call {{.*}}@llvm.nearbyint.f80(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.nearbyint.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.nearbyint.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.nearbyint.f80(

  nextafter(f,f);  nextafterf(f,f); nextafterl(f,f);

// NO__ERRNO: call double @nextafter({{.*}}) [[READNONE]]
// NO__ERRNO: call float @nextafterf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @nextafterl({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @nextafter({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @nextafterf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @nextafterl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call double @nextafter({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call float @nextafterf({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call x86_fp80 @nextafterl({{.*}}) [[NOT_READNONE]]

  nexttoward(f,f); nexttowardf(f,f);nexttowardl(f,f);

// NO__ERRNO: call double @nexttoward({{.*}}) [[READNONE]]
// NO__ERRNO: call float @nexttowardf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @nexttowardl({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @nexttoward({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @nexttowardf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @nexttowardl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call double @nexttoward({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call float @nexttowardf({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call x86_fp80 @nexttowardl({{.*}}) [[NOT_READNONE]]

  remainder(f,f);  remainderf(f,f); remainderl(f,f);

// NO__ERRNO: call double @remainder({{.*}}) [[READNONE]]
// NO__ERRNO: call float @remainderf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @remainderl({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @remainder({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @remainderf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @remainderl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call double @remainder({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call float @remainderf({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call x86_fp80 @remainderl({{.*}}) [[NOT_READNONE]]

  remquo(f,f,i);  remquof(f,f,i); remquol(f,f,i);

// NO__ERRNO: call double @remquo({{.*}}) [[NOT_READNONE]]
// NO__ERRNO: call float @remquof({{.*}}) [[NOT_READNONE]]
// NO__ERRNO: call x86_fp80 @remquol({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call double @remquo({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @remquof({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @remquol({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call double @remquo({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call float @remquof({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call x86_fp80 @remquol({{.*}}) [[NOT_READNONE]]

  rint(f);       rintf(f);      rintl(f);

// NO__ERRNO: call {{.*}}@llvm.rint.f64(
// NO__ERRNO: call {{.*}}@llvm.rint.f32(
// NO__ERRNO: call {{.*}}@llvm.rint.f80(
// HAS_ERRNO: call {{.*}}@llvm.rint.f64(
// HAS_ERRNO: call {{.*}}@llvm.rint.f32(
// HAS_ERRNO: call {{.*}}@llvm.rint.f80(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.rint.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.rint.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.rint.f80(

  round(f);      roundf(f);     roundl(f);

// NO__ERRNO: call {{.*}}@llvm.round.f64(
// NO__ERRNO: call {{.*}}@llvm.round.f32(
// NO__ERRNO: call {{.*}}@llvm.round.f80(
// HAS_ERRNO: call {{.*}}@llvm.round.f64(
// HAS_ERRNO: call {{.*}}@llvm.round.f32(
// HAS_ERRNO: call {{.*}}@llvm.round.f80(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.round.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.round.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.round.f80(

  scalbln(f,f);    scalblnf(f,f);   scalblnl(f,f);

// NO__ERRNO: call double @scalbln({{.*}}) [[READNONE]]
// NO__ERRNO: call float @scalblnf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @scalblnl({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @scalbln({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @scalblnf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @scalblnl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call double @scalbln({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call float @scalblnf({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call x86_fp80 @scalblnl({{.*}}) [[NOT_READNONE]]

  scalbn(f,f);     scalbnf(f,f);    scalbnl(f,f);

// NO__ERRNO: call double @scalbn({{.*}}) [[READNONE]]
// NO__ERRNO: call float @scalbnf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @scalbnl({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @scalbn({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @scalbnf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @scalbnl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call double @scalbn({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call float @scalbnf({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call x86_fp80 @scalbnl({{.*}}) [[NOT_READNONE]]

  sin(f);        sinf(f);       sinl(f);

// NO__ERRNO: call {{.*}}@llvm.sin.f64(
// NO__ERRNO: call {{.*}}@llvm.sin.f32(
// NO__ERRNO: call {{.*}}@llvm.sin.f80(
// HAS_ERRNO: call double @sin({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @sinf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @sinl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.sin.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.sin.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.sin.f80(

  sinh(f);       sinhf(f);      sinhl(f);

// NO__ERRNO: call {{.*}}@llvm.sinh.f64(
// NO__ERRNO: call {{.*}}@llvm.sinh.f32(
// NO__ERRNO: call {{.*}}@llvm.sinh.f80(
// HAS_ERRNO: call double @sinh({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @sinhf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @sinhl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.sinh.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.sinh.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.sinh.f80(

sincos(f, d, d);       sincosf(f, fp, fp);        sincosl(f, l, l);

// NO__ERRNO: call {{.*}}@llvm.sincos.f64(
// NO__ERRNO: call {{.*}}@llvm.sincos.f32(
// NO__ERRNO: call {{.*}}@llvm.sincos.f80(
// HAS_ERRNO: call void @sincos({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call void @sincosf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call void @sincosl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call void @sincos({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call void @sincosf({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call void @sincosl({{.*}}) [[NOT_READNONE]]

  sqrt(f);       sqrtf(f);      sqrtl(f);

// NO__ERRNO: call {{.*}}@llvm.sqrt.f64(
// NO__ERRNO: call {{.*}}@llvm.sqrt.f32(
// NO__ERRNO: call {{.*}}@llvm.sqrt.f80(
// HAS_ERRNO: call double @sqrt({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @sqrtf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @sqrtl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.sqrt.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.sqrt.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.sqrt.f80(

  tan(f);        tanf(f);       tanl(f);

// NO__ERRNO: call {{.*}}@llvm.tan.f64(
// NO__ERRNO: call {{.*}}@llvm.tan.f32(
// NO__ERRNO: call {{.*}}@llvm.tan.f80(
// HAS_ERRNO: call double @tan({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @tanf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @tanl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.tan.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.tan.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.tan.f80(

  tanh(f);       tanhf(f);      tanhl(f);

// NO__ERRNO: call {{.*}}@llvm.tanh.f64(
// NO__ERRNO: call {{.*}}@llvm.tanh.f32(
// NO__ERRNO: call {{.*}}@llvm.tanh.f80(
// HAS_ERRNO: call double @tanh({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @tanhf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @tanhl({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.tanh.f64(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.tanh.f32(
// HAS_MAYTRAP: call {{.*}}@llvm.experimental.constrained.tanh.f80(

  tgamma(f);     tgammaf(f);    tgammal(f);

// NO__ERRNO: call double @tgamma({{.*}}) [[READNONE]]
// NO__ERRNO: call float @tgammaf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @tgammal({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @tgamma({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @tgammaf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @tgammal({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call double @tgamma({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call float @tgammaf({{.*}}) [[NOT_READNONE]]
// HAS_MAYTRAP: call x86_fp80 @tgammal({{.*}}) [[NOT_READNONE]]

  trunc(f);      truncf(f);     truncl(f);

// NO__ERRNO: call {{.*}}@llvm.trunc.f64(
// NO__ERRNO: call {{.*}}@llvm.trunc.f32(
// NO__ERRNO: call {{.*}}@llvm.trunc.f80(
// HAS_ERRNO: call {{.*}}@llvm.trunc.f64(
// HAS_ERRNO: call {{.*}}@llvm.trunc.f32(
// HAS_ERRNO: call {{.*}}@llvm.trunc.f80(
};

// NO__ERRNO-DAG: attributes [[NOT_READNONE]] = { nounwind }
// NO__ERRNO-DAG: attributes [[READNONE]] = { nounwind willreturn memory(none) }
// NO__ERRNO-DAG: attributes [[READONLY]] = { nounwind willreturn memory(read) }
// HAS_ERRNO-DAG: attributes [[NOT_READNONE]] = { nounwind }
// HAS_ERRNO-DAG: attributes [[READONLY]] = { nounwind willreturn memory(read) }
// HAS_ERRNO-DAG: attributes [[READNONE]] = { nounwind willreturn memory(none) }
// HAS_MAYTRAP-DAG: attributes [[NOT_READNONE]] = { nounwind strictfp }
// HAS_MAYTRAP-DAG: attributes [[READONLY]] = { nounwind strictfp willreturn memory(read) }
// HAS_MAYTRAP-DAG: attributes [[READNONE]] = { nounwind strictfp willreturn memory(none) }



