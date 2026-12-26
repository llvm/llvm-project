// RUN: %clang_cc1 -Wno-error=incompatible-pointer-types -triple x86_64-unknown-unknown -w -o - -emit-llvm %s | FileCheck %s -check-prefix=NO__ERRNO
// RUN: %clang_cc1 -Wno-error=incompatible-pointer-types -triple x86_64-unknown-unknown -w -o - -emit-llvm -fmath-errno %s | FileCheck %s -check-prefix=HAS_ERRNO
// RUN: %clang_cc1 -Wno-error=incompatible-pointer-types -triple x86_64-unknown-unknown -w -o - -emit-llvm -disable-llvm-passes -O2 %s | FileCheck %s -check-prefix=NO__ERRNO
// RUN: %clang_cc1 -Wno-error=incompatible-pointer-types -triple x86_64-unknown-unknown -w -o - -emit-llvm -disable-llvm-passes -O2 -fmath-errno %s | FileCheck %s -check-prefix=HAS_ERRNO
// RUN: %clang_cc1 -Wno-error=incompatible-pointer-types -triple x86_64-unknown-unknown-gnu -w -o - -emit-llvm -fmath-errno %s | FileCheck %s --check-prefix=HAS_ERRNO_GNU
// RUN: %clang_cc1 -Wno-error=incompatible-pointer-types -triple x86_64-unknown-windows-msvc -w -o - -emit-llvm -fmath-errno %s | FileCheck %s --check-prefix=HAS_ERRNO_WIN

// Test attributes and codegen of math builtins.

void foo(double *d, float f, float *fp, long double *l, int *i, const char *c) {
  f = __builtin_fmod(f,f);    f = __builtin_fmodf(f,f);   f =  __builtin_fmodl(f,f);  f = __builtin_fmodf128(f,f);

// NO__ERRNO: frem double
// NO__ERRNO: frem float
// NO__ERRNO: frem x86_fp80
// NO__ERRNO: frem fp128

// HAS_ERRNO: call double @fmod({{.*}}) [[NOT_READNONE:#[0-9]+]]
// HAS_ERRNO: call float @fmodf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @fmodl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @fmodf128({{.*}}) [[NOT_READNONE]]

  __builtin_atan2(f,f);    __builtin_atan2f(f,f) ;  __builtin_atan2l(f, f); __builtin_atan2f128(f,f);

// NO__ERRNO: call {{.*}}@llvm.atan2.f64(
// NO__ERRNO: call {{.*}}@llvm.atan2.f32(
// NO__ERRNO: call {{.*}}@llvm.atan2.f80(
// NO__ERRNO: call {{.*}}@llvm.atan2.f128(
// HAS_ERRNO: call double @atan2({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @atan2f({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @atan2l({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @atan2f128({{.*}}) [[NOT_READNONE]]

  __builtin_copysign(f,f); __builtin_copysignf(f,f); __builtin_copysignl(f,f); __builtin_copysignf128(f,f);

// NO__ERRNO: call {{.*}}@llvm.copysign.f64(
// NO__ERRNO: call {{.*}}@llvm.copysign.f32(
// NO__ERRNO: call {{.*}}@llvm.copysign.f80(
// NO__ERRNO: call {{.*}}@llvm.copysign.f128(
// HAS_ERRNO: call {{.*}}@llvm.copysign.f64(
// HAS_ERRNO: call {{.*}}@llvm.copysign.f32(
// HAS_ERRNO: call {{.*}}@llvm.copysign.f80(
// HAS_ERRNO: call {{.*}}@llvm.copysign.f128(

  __builtin_fabs(f);       __builtin_fabsf(f);      __builtin_fabsl(f); __builtin_fabsf128(f);

// NO__ERRNO: call {{.*}}@llvm.fabs.f64(
// NO__ERRNO: call {{.*}}@llvm.fabs.f32(
// NO__ERRNO: call {{.*}}@llvm.fabs.f80(
// NO__ERRNO: call {{.*}}@llvm.fabs.f128(
// HAS_ERRNO: call {{.*}}@llvm.fabs.f64(
// HAS_ERRNO: call {{.*}}@llvm.fabs.f32(
// HAS_ERRNO: call {{.*}}@llvm.fabs.f80(
// HAS_ERRNO: call {{.*}}@llvm.fabs.f128(

  __builtin_frexp(f,i);    __builtin_frexpf(f,i);   __builtin_frexpl(f,i); __builtin_frexpf128(f,i);

// NO__ERRNO: [[FREXP_F64:%.+]] = call { double, i32 } @llvm.frexp.f64.i32(double %{{.+}})
// NO__ERRNO-NEXT: [[FREXP_F64_1:%.+]] = extractvalue { double, i32 } [[FREXP_F64]], 1
// NO__ERRNO-NEXT: store i32 [[FREXP_F64_1]], ptr %{{.+}}, align 4
// NO__ERRNO-NEXT: [[FREXP_F64_0:%.+]] = extractvalue { double, i32 } [[FREXP_F64]], 0
// NO__ERRNO: [[FREXP_F32:%.+]] = call { float, i32 } @llvm.frexp.f32.i32(float %{{.+}})
// NO__ERRNO-NEXT: [[FREXP_F32_1:%.+]] = extractvalue { float, i32 } [[FREXP_F32]], 1
// NO__ERRNO-NEXT: store i32 [[FREXP_F32_1]], ptr %{{.+}}, align 4
// NO__ERRNO-NEXT: [[FREXP_F32_0:%.+]] = extractvalue { float, i32 } [[FREXP_F32]], 0
// NO__ERRNO: [[FREXP_F80:%.+]] = call { x86_fp80, i32 } @llvm.frexp.f80.i32(x86_fp80 %{{.+}})
// NO__ERRNO-NEXT: [[FREXP_F80_1:%.+]] = extractvalue { x86_fp80, i32 } [[FREXP_F80]], 1
// NO__ERRNO-NEXT: store i32 [[FREXP_F80_1]], ptr %{{.+}}, align 4
// NO__ERRNO-NEXT: [[FREXP_F80_0:%.+]] = extractvalue { x86_fp80, i32 } [[FREXP_F80]], 0
// NO__ERRNO: [[FREXP_F128:%.+]] = call { fp128, i32 } @llvm.frexp.f128.i32(fp128 %{{.+}})
// NO__ERRNO-NEXT: [[FREXP_F128_1:%.+]] = extractvalue { fp128, i32 } [[FREXP_F128]], 1
// NO__ERRNO-NEXT: store i32 [[FREXP_F128_1]], ptr %{{.+}}, align 4
// NO__ERRNO-NEXT: [[FREXP_F128_0:%.+]] = extractvalue { fp128, i32 } [[FREXP_F128]], 0
// HAS_ERRNO: call {{.*}}@llvm.frexp.f64.i32(
// HAS_ERRNO: call {{.*}}@llvm.frexp.f32.i32(
// HAS_ERRNO: call {{.*}}@llvm.frexp.f80.i32(
// HAS_ERRNO: call {{.*}}@llvm.frexp.f128.i32(

  __builtin_huge_val();    __builtin_huge_valf();   __builtin_huge_vall(); __builtin_huge_valf128();

// NO__ERRNO-NOT: .huge
// NO__ERRNO-NOT: @huge
// HAS_ERRNO-NOT: .huge
// HAS_ERRNO-NOT: @huge

  __builtin_inf();    __builtin_inff();   __builtin_infl(); __builtin_inff128();

// NO__ERRNO-NOT: .inf
// NO__ERRNO-NOT: @inf
// HAS_ERRNO-NOT: .inf
// HAS_ERRNO-NOT: @inf

  __builtin_ldexp(f,f);    __builtin_ldexpf(f,f);   __builtin_ldexpl(f,f);  __builtin_ldexpf128(f,f);

// NO__ERRNO: call {{.*}}@llvm.ldexp.f64.i32(
// NO__ERRNO: call {{.*}}@llvm.ldexp.f32.i32(
// NO__ERRNO: call {{.*}}@llvm.ldexp.f80.i32(
// NO__ERRNO: call {{.*}}@llvm.ldexp.f128.i32(
// HAS_ERRNO: call double @ldexp({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @ldexpf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @ldexpl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @ldexpf128({{.*}}) [[NOT_READNONE]]

  __builtin_modf(f,d);       __builtin_modff(f,fp);      __builtin_modfl(f,l); __builtin_modff128(f,l);

// NO__ERRNO: [[MODF_F64:%.+]] = call { double, double } @llvm.modf.f64(double %{{.+}})
// NO__ERRNO-NEXT: [[MODF_F64_FP:%.+]] = extractvalue { double, double } [[MODF_F64]], 0
// NO__ERRNO-NEXT: [[MODF_F64_IP:%.+]] = extractvalue { double, double } [[MODF_F64]], 1
// NO__ERRNO-NEXT: store double [[MODF_F64_IP]], ptr %{{.+}}, align 8
// NO__ERRNO: [[MODF_F32:%.+]] = call { float, float } @llvm.modf.f32(float %{{.+}})
// NO__ERRNO-NEXT: [[MODF_F32_FP:%.+]] = extractvalue { float, float } [[MODF_F32]], 0
// NO__ERRNO-NEXT: [[MODF_F32_IP:%.+]] = extractvalue { float, float } [[MODF_F32]], 1
// NO__ERRNO-NEXT: store float [[MODF_F32_IP]], ptr %{{.+}}, align 4
// NO__ERRNO: [[MODF_F80:%.+]] = call { x86_fp80, x86_fp80 } @llvm.modf.f80(x86_fp80 %{{.+}})
// NO__ERRNO-NEXT: [[MODF_F80_FP:%.+]] = extractvalue { x86_fp80, x86_fp80 } [[MODF_F80]], 0
// NO__ERRNO-NEXT: [[MODF_F80_IP:%.+]] = extractvalue { x86_fp80, x86_fp80 } [[MODF_F80]], 1
// NO__ERRNO-NEXT: store x86_fp80 [[MODF_F80_IP]], ptr %{{.+}}, align 16
// NO__ERRNO: call fp128 @modff128(fp128 noundef %{{.+}}, ptr noundef %{{.+}}) [[NOT_READNONE:#[0-9]+]]
// HAS_ERRNO: call {{.*}}@llvm.modf.f64(
// HAS_ERRNO: call {{.*}}@llvm.modf.f32(
// HAS_ERRNO: call {{.*}}@llvm.modf.f80(
// HAS_ERRNO: call fp128 @modff128({{.*}}) [[NOT_READNONE]]

  __builtin_nan(c);        __builtin_nanf(c);       __builtin_nanl(c); __builtin_nanf128(c);

// NO__ERRNO: call double @nan({{.*}}) [[PURE:#[0-9]+]]
// NO__ERRNO: call float @nanf({{.*}}) [[PURE]]
// NO__ERRNO: call x86_fp80 @nanl({{.*}}) [[PURE]]
// NO__ERRNO: call fp128 @nanf128({{.*}}) [[PURE]]
// HAS_ERRNO: call double @nan({{.*}}) [[PURE:#[0-9]+]]
// HAS_ERRNO: call float @nanf({{.*}}) [[PURE]]
// HAS_ERRNO: call x86_fp80 @nanl({{.*}}) [[PURE]]
// HAS_ERRNO: call fp128 @nanf128({{.*}}) [[PURE]]

  __builtin_nans(c);        __builtin_nansf(c);       __builtin_nansl(c); __builtin_nansf128(c);

// NO__ERRNO: call double @nans({{.*}}) [[PURE]]
// NO__ERRNO: call float @nansf({{.*}}) [[PURE]]
// NO__ERRNO: call x86_fp80 @nansl({{.*}}) [[PURE]]
// NO__ERRNO: call fp128 @nansf128({{.*}}) [[PURE]]
// HAS_ERRNO: call double @nans({{.*}}) [[PURE]]
// HAS_ERRNO: call float @nansf({{.*}}) [[PURE]]
// HAS_ERRNO: call x86_fp80 @nansl({{.*}}) [[PURE]]
// HAS_ERRNO: call fp128 @nansf128({{.*}}) [[PURE]]

  __builtin_pow(f,f);        __builtin_powf(f,f);       __builtin_powl(f,f); __builtin_powf128(f,f);

// NO__ERRNO: call {{.*}}@llvm.pow.f64(
// NO__ERRNO: call {{.*}}@llvm.pow.f32(
// NO__ERRNO: call {{.*}}@llvm.pow.f80(
// NO__ERRNO: call {{.*}}@llvm.pow.f128(
// HAS_ERRNO: call double @pow({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @powf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @powl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @powf128({{.*}}) [[NOT_READNONE]]

  __builtin_powi(f,f);        __builtin_powif(f,f);       __builtin_powil(f,f);

// NO__ERRNO: call {{.*}}@llvm.powi.f64.i32(
// NO__ERRNO: call {{.*}}@llvm.powi.f32.i32(
// NO__ERRNO: call {{.*}}@llvm.powi.f80.i32(
// HAS_ERRNO: call {{.*}}@llvm.powi.f64.i32(
// HAS_ERRNO: call {{.*}}@llvm.powi.f32.i32(
// HAS_ERRNO: call {{.*}}@llvm.powi.f80.i32(

  /* math */
  __builtin_acos(f);       __builtin_acosf(f);      __builtin_acosl(f); __builtin_acosf128(f);

// NO__ERRNO: call {{.*}}@llvm.acos.f64(
// NO__ERRNO: call {{.*}}@llvm.acos.f32(
// NO__ERRNO: call {{.*}}@llvm.acos.f80(
// NO__ERRNO: call {{.*}}@llvm.acos.f128(
// HAS_ERRNO: call double @acos({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @acosf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @acosl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @acosf128({{.*}}) [[NOT_READNONE]]

  __builtin_acosh(f);      __builtin_acoshf(f);     __builtin_acoshl(f);  __builtin_acoshf128(f);

// NO__ERRNO: call double @acosh({{.*}}) [[READNONE:#[0-9]+]]
// NO__ERRNO: call float @acoshf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @acoshl({{.*}}) [[READNONE]]
// NO__ERRNO: call fp128 @acoshf128({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @acosh({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @acoshf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @acoshl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @acoshf128({{.*}}) [[NOT_READNONE]]

  __builtin_asin(f);       __builtin_asinf(f);      __builtin_asinl(f); __builtin_asinf128(f);

// NO__ERRNO: call {{.*}}@llvm.asin.f64(
// NO__ERRNO: call {{.*}}@llvm.asin.f32(
// NO__ERRNO: call {{.*}}@llvm.asin.f80(
// NO__ERRNO: call {{.*}}@llvm.asin.f128(
// HAS_ERRNO: call double @asin({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @asinf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @asinl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @asinf128({{.*}}) [[NOT_READNONE]]

  __builtin_asinh(f);      __builtin_asinhf(f);     __builtin_asinhl(f); __builtin_asinhf128(f);

// NO__ERRNO: call double @asinh({{.*}}) [[READNONE]]
// NO__ERRNO: call float @asinhf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @asinhl({{.*}}) [[READNONE]]
// NO__ERRNO: call fp128 @asinhf128({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @asinh({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @asinhf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @asinhl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @asinhf128({{.*}}) [[NOT_READNONE]]

  __builtin_atan(f);       __builtin_atanf(f);      __builtin_atanl(f); __builtin_atanf128(f);

// NO__ERRNO: call {{.*}}@llvm.atan.f64(
// NO__ERRNO: call {{.*}}@llvm.atan.f32(
// NO__ERRNO: call {{.*}}@llvm.atan.f80(
// NO__ERRNO: call {{.*}}@llvm.atan.f128(
// HAS_ERRNO: call double @atan({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @atanf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @atanl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @atanf128({{.*}}) [[NOT_READNONE]]

  __builtin_atanh(f);      __builtin_atanhf(f);     __builtin_atanhl(f); __builtin_atanhf128(f);

// NO__ERRNO: call double @atanh({{.*}}) [[READNONE]]
// NO__ERRNO: call float @atanhf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @atanhl({{.*}}) [[READNONE]]
// NO__ERRNO: call fp128 @atanhf128({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @atanh({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @atanhf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @atanhl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @atanhf128({{.*}}) [[NOT_READNONE]]

  __builtin_cbrt(f);       __builtin_cbrtf(f);      __builtin_cbrtl(f); __builtin_cbrtf128(f);

// NO__ERRNO: call double @cbrt({{.*}}) [[READNONE]]
// NO__ERRNO: call float @cbrtf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @cbrtl({{.*}}) [[READNONE]]
// NO__ERRNO: call fp128 @cbrtf128({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @cbrt({{.*}}) [[READNONE:#[0-9]+]]
// HAS_ERRNO: call float @cbrtf({{.*}}) [[READNONE]]
// HAS_ERRNO: call x86_fp80 @cbrtl({{.*}}) [[READNONE]]
// HAS_ERRNO: call fp128 @cbrtf128({{.*}}) [[READNONE]]

  __builtin_ceil(f);       __builtin_ceilf(f);      __builtin_ceill(f); __builtin_ceilf128(f);

// NO__ERRNO: call {{.*}}@llvm.ceil.f64(
// NO__ERRNO: call {{.*}}@llvm.ceil.f32(
// NO__ERRNO: call {{.*}}@llvm.ceil.f80(
// NO__ERRNO: call {{.*}}@llvm.ceil.f128(
// HAS_ERRNO: call {{.*}}@llvm.ceil.f64(
// HAS_ERRNO: call {{.*}}@llvm.ceil.f32(
// HAS_ERRNO: call {{.*}}@llvm.ceil.f80(
// HAS_ERRNO: call {{.*}}@llvm.ceil.f128(

  __builtin_cos(f);        __builtin_cosf(f);       __builtin_cosl(f); __builtin_cosf128(f);

// NO__ERRNO: call {{.*}}@llvm.cos.f64(
// NO__ERRNO: call {{.*}}@llvm.cos.f32(
// NO__ERRNO: call {{.*}}@llvm.cos.f80(
// NO__ERRNO: call {{.*}}@llvm.cos.f128(
// HAS_ERRNO: call double @cos({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @cosf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @cosl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @cosf128({{.*}}) [[NOT_READNONE]]

  __builtin_cosh(f);       __builtin_coshf(f);      __builtin_coshl(f); __builtin_coshf128(f);

// NO__ERRNO: call {{.*}}@llvm.cosh.f64(
// NO__ERRNO: call {{.*}}@llvm.cosh.f32(
// NO__ERRNO: call {{.*}}@llvm.cosh.f80(
// NO__ERRNO: call {{.*}}@llvm.cosh.f128(
// HAS_ERRNO: call double @cosh({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @coshf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @coshl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @coshf128({{.*}}) [[NOT_READNONE]]

  __builtin_erf(f);        __builtin_erff(f);       __builtin_erfl(f); __builtin_erff128(f);

// NO__ERRNO: call double @erf({{.*}}) [[READNONE]]
// NO__ERRNO: call float @erff({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @erfl({{.*}}) [[READNONE]]
// NO__ERRNO: call fp128 @erff128({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @erf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @erff({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @erfl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @erff128({{.*}}) [[NOT_READNONE]]

__builtin_erfc(f);       __builtin_erfcf(f);      __builtin_erfcl(f); __builtin_erfcf128(f);

// NO__ERRNO: call double @erfc({{.*}}) [[READNONE]]
// NO__ERRNO: call float @erfcf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @erfcl({{.*}}) [[READNONE]]
// NO__ERRNO: call fp128 @erfcf128({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @erfc({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @erfcf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @erfcl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @erfcf128({{.*}}) [[NOT_READNONE]]

__builtin_exp(f);        __builtin_expf(f);       __builtin_expl(f); __builtin_expf128(f);

// NO__ERRNO: call {{.*}}@llvm.exp.f64(
// NO__ERRNO: call {{.*}}@llvm.exp.f32(
// NO__ERRNO: call {{.*}}@llvm.exp.f80(
// NO__ERRNO: call {{.*}}@llvm.exp.f128(
// HAS_ERRNO: call double @exp({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @expf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @expl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @expf128({{.*}}) [[NOT_READNONE]]

__builtin_exp2(f);       __builtin_exp2f(f);      __builtin_exp2l(f); __builtin_exp2f128(f);

// NO__ERRNO: call {{.*}}@llvm.exp2.f64(
// NO__ERRNO: call {{.*}}@llvm.exp2.f32(
// NO__ERRNO: call {{.*}}@llvm.exp2.f80(
// NO__ERRNO: call {{.*}}@llvm.exp2.f128(
// HAS_ERRNO: call double @exp2({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @exp2f({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @exp2l({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @exp2f128({{.*}}) [[NOT_READNONE]]

__builtin_exp10(f);       __builtin_exp10f(f);      __builtin_exp10l(f); __builtin_exp10f128(f);

// NO__ERRNO: call {{.*}}@llvm.exp10.f64(
// NO__ERRNO: call {{.*}}@llvm.exp10.f32(
// NO__ERRNO: call {{.*}}@llvm.exp10.f80(
// NO__ERRNO: call {{.*}}@llvm.exp10.f128(
// HAS_ERRNO: call double @exp10({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @exp10f({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @exp10l({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @exp10f128({{.*}}) [[NOT_READNONE]]

__builtin_expm1(f);      __builtin_expm1f(f);     __builtin_expm1l(f); __builtin_expm1f128(f);

// NO__ERRNO: call double @expm1({{.*}}) [[READNONE]]
// NO__ERRNO: call float @expm1f({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @expm1l({{.*}}) [[READNONE]]
// NO__ERRNO: call fp128 @expm1f128({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @expm1({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @expm1f({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @expm1l({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @expm1f128({{.*}}) [[NOT_READNONE]]

__builtin_fdim(f,f);       __builtin_fdimf(f,f);      __builtin_fdiml(f,f); __builtin_fdimf128(f,f);

// NO__ERRNO: call double @fdim({{.*}}) [[READNONE]]
// NO__ERRNO: call float @fdimf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @fdiml({{.*}}) [[READNONE]]
// NO__ERRNO: call fp128 @fdimf128({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @fdim({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @fdimf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @fdiml({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @fdimf128({{.*}}) [[NOT_READNONE]]

__builtin_floor(f);      __builtin_floorf(f);     __builtin_floorl(f); __builtin_floorf128(f);

// NO__ERRNO: call {{.*}}@llvm.floor.f64(
// NO__ERRNO: call {{.*}}@llvm.floor.f32(
// NO__ERRNO: call {{.*}}@llvm.floor.f80(
// NO__ERRNO: call {{.*}}@llvm.floor.f128(
// HAS_ERRNO: call {{.*}}@llvm.floor.f64(
// HAS_ERRNO: call {{.*}}@llvm.floor.f32(
// HAS_ERRNO: call {{.*}}@llvm.floor.f80(
// HAS_ERRNO: call {{.*}}@llvm.floor.f128(

__builtin_fma(f,f,f);        __builtin_fmaf(f,f,f);       __builtin_fmal(f,f,f); __builtin_fmaf128(f,f,f);  __builtin_fmaf16(f,f,f);

// NO__ERRNO: call {{.*}}@llvm.fma.f64(
// NO__ERRNO: call {{.*}}@llvm.fma.f32(
// NO__ERRNO: call {{.*}}@llvm.fma.f80(
// NO__ERRNO: call {{.*}}@llvm.fma.f128(
// NO__ERRNO: call {{.*}}@llvm.fma.f16(
// HAS_ERRNO: call double @fma({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @fmaf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @fmal({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @fmaf128({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call half @fmaf16({{.*}}) [[NOT_READNONE]]

// On GNU or Win, fma never sets errno, so we can convert to the intrinsic.

// HAS_ERRNO_GNU: call {{.*}}@llvm.fma.f64(
// HAS_ERRNO_GNU: call {{.*}}@llvm.fma.f32(
// HAS_ERRNO_GNU: call {{.*}}@llvm.fma.f80(
// HAS_ERRNO_GNU: call {{.*}}@llvm.fma.f16(

// HAS_ERRNO_WIN: call {{.*}}@llvm.fma.f64(
// HAS_ERRNO_WIN: call {{.*}}@llvm.fma.f32(
// Long double is just double on win, so no f80 use/declaration.
// HAS_ERRNO_WIN-NOT: call {{.*}}@llvm.fma.f80(
// HAS_ERRNO_WIN: call {{.*}}@llvm.fma.f16(

__builtin_fmax(f,f);       __builtin_fmaxf(f,f);      __builtin_fmaxl(f,f); __builtin_fmaxf128(f,f);

// NO__ERRNO: call {{.*}}@llvm.maxnum.f64(
// NO__ERRNO: call {{.*}}@llvm.maxnum.f32(
// NO__ERRNO: call {{.*}}@llvm.maxnum.f80(
// NO__ERRNO: call {{.*}}@llvm.maxnum.f128(
// HAS_ERRNO: call {{.*}}@llvm.maxnum.f64(
// HAS_ERRNO: call {{.*}}@llvm.maxnum.f32(
// HAS_ERRNO: call {{.*}}@llvm.maxnum.f80(
// HAS_ERRNO: call {{.*}}@llvm.maxnum.f128(

__builtin_fmin(f,f);       __builtin_fminf(f,f);      __builtin_fminl(f,f); __builtin_fminf128(f,f);

// NO__ERRNO: call {{.*}}@llvm.minnum.f64(
// NO__ERRNO: call {{.*}}@llvm.minnum.f32(
// NO__ERRNO: call {{.*}}@llvm.minnum.f80(
// NO__ERRNO: call {{.*}}@llvm.minnum.f128(
// HAS_ERRNO: call {{.*}}@llvm.minnum.f64(
// HAS_ERRNO: call {{.*}}@llvm.minnum.f32(
// HAS_ERRNO: call {{.*}}@llvm.minnum.f80(
// HAS_ERRNO: call {{.*}}@llvm.minnum.f128(

__builtin_hypot(f,f);      __builtin_hypotf(f,f);     __builtin_hypotl(f,f); __builtin_hypotf128(f,f);

// NO__ERRNO: call double @hypot({{.*}}) [[READNONE]]
// NO__ERRNO: call float @hypotf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @hypotl({{.*}}) [[READNONE]]
// NO__ERRNO: call fp128 @hypotf128({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @hypot({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @hypotf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @hypotl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @hypotf128({{.*}}) [[NOT_READNONE]]

__builtin_ilogb(f);      __builtin_ilogbf(f);     __builtin_ilogbl(f); __builtin_ilogbf128(f);

// NO__ERRNO: call i32 @ilogb({{.*}}) [[READNONE]]
// NO__ERRNO: call i32 @ilogbf({{.*}}) [[READNONE]]
// NO__ERRNO: call i32 @ilogbl({{.*}}) [[READNONE]]
// NO__ERRNO: call i32 @ilogbf128({{.*}}) [[READNONE]]
// HAS_ERRNO: call i32 @ilogb({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call i32 @ilogbf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call i32 @ilogbl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call i32 @ilogbf128({{.*}}) [[NOT_READNONE]]

__builtin_lgamma(f);     __builtin_lgammaf(f);    __builtin_lgammal(f); __builtin_lgammaf128(f);

// NO__ERRNO: call double @lgamma({{.*}}) [[NOT_READNONE]]
// NO__ERRNO: call float @lgammaf({{.*}}) [[NOT_READNONE]]
// NO__ERRNO: call x86_fp80 @lgammal({{.*}}) [[NOT_READNONE]]
// NO__ERRNO: call fp128 @lgammaf128({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call double @lgamma({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @lgammaf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @lgammal({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @lgammaf128({{.*}}) [[NOT_READNONE]]

__builtin_llrint(f);     __builtin_llrintf(f);    __builtin_llrintl(f); __builtin_llrintf128(f);

// NO__ERRNO: call {{.*}}@llvm.llrint.i64.f64(
// NO__ERRNO: call {{.*}}@llvm.llrint.i64.f32(
// NO__ERRNO: call {{.*}}@llvm.llrint.i64.f80(
// NO__ERRNO: call {{.*}}@llvm.llrint.i64.f128(
// HAS_ERRNO: call i64 @llrint({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call i64 @llrintf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call i64 @llrintl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call i64 @llrintf128({{.*}}) [[NOT_READNONE]]

__builtin_llround(f);    __builtin_llroundf(f);   __builtin_llroundl(f); __builtin_llroundf128(f);

// NO__ERRNO: call {{.*}}@llvm.llround.i64.f64(
// NO__ERRNO: call {{.*}}@llvm.llround.i64.f32(
// NO__ERRNO: call {{.*}}@llvm.llround.i64.f80(
// NO__ERRNO: call {{.*}}@llvm.llround.i64.f128(
// HAS_ERRNO: call i64 @llround({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call i64 @llroundf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call i64 @llroundl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call i64 @llroundf128({{.*}}) [[NOT_READNONE]]

__builtin_log(f);        __builtin_logf(f);       __builtin_logl(f); __builtin_logf128(f);

// NO__ERRNO: call {{.*}}@llvm.log.f64(
// NO__ERRNO: call {{.*}}@llvm.log.f32(
// NO__ERRNO: call {{.*}}@llvm.log.f80(
// NO__ERRNO: call {{.*}}@llvm.log.f128(
// HAS_ERRNO: call double @log({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @logf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @logl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @logf128({{.*}}) [[NOT_READNONE]]

__builtin_log10(f);      __builtin_log10f(f);     __builtin_log10l(f); __builtin_log10f128(f);

// NO__ERRNO: call {{.*}}@llvm.log10.f64(
// NO__ERRNO: call {{.*}}@llvm.log10.f32(
// NO__ERRNO: call {{.*}}@llvm.log10.f80(
// NO__ERRNO: call {{.*}}@llvm.log10.f128(
// HAS_ERRNO: call double @log10({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @log10f({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @log10l({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @log10f128({{.*}}) [[NOT_READNONE]]

__builtin_log1p(f);      __builtin_log1pf(f);     __builtin_log1pl(f); __builtin_log1pf128(f);

// NO__ERRNO: call double @log1p({{.*}}) [[READNONE]]
// NO__ERRNO: call float @log1pf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @log1pl({{.*}}) [[READNONE]]
// NO__ERRNO: call fp128 @log1pf128({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @log1p({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @log1pf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @log1pl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @log1pf128({{.*}}) [[NOT_READNONE]]

__builtin_log2(f);       __builtin_log2f(f);      __builtin_log2l(f); __builtin_log2f128(f);

// NO__ERRNO: call {{.*}}@llvm.log2.f64(
// NO__ERRNO: call {{.*}}@llvm.log2.f32(
// NO__ERRNO: call {{.*}}@llvm.log2.f80(
// NO__ERRNO: call {{.*}}@llvm.log2.f128(
// HAS_ERRNO: call double @log2({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @log2f({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @log2l({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @log2f128({{.*}}) [[NOT_READNONE]]

__builtin_logb(f);       __builtin_logbf(f);      __builtin_logbl(f); __builtin_logbf128(f);

// NO__ERRNO: call double @logb({{.*}}) [[READNONE]]
// NO__ERRNO: call float @logbf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @logbl({{.*}}) [[READNONE]]
// NO__ERRNO: call fp128 @logbf128({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @logb({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @logbf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @logbl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @logbf128({{.*}}) [[NOT_READNONE]]

__builtin_lrint(f);      __builtin_lrintf(f);     __builtin_lrintl(f); __builtin_lrintf128(f);

// NO__ERRNO: call {{.*}}@llvm.lrint.i64.f64(
// NO__ERRNO: call {{.*}}@llvm.lrint.i64.f32(
// NO__ERRNO: call {{.*}}@llvm.lrint.i64.f80(
// NO__ERRNO: call {{.*}}@llvm.lrint.i64.f128(
// HAS_ERRNO: call i64 @lrint({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call i64 @lrintf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call i64 @lrintl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call i64 @lrintf128({{.*}}) [[NOT_READNONE]]

__builtin_lround(f);     __builtin_lroundf(f);    __builtin_lroundl(f);  __builtin_lroundf128(f);

// NO__ERRNO: call {{.*}}@llvm.lround.i64.f64(
// NO__ERRNO: call {{.*}}@llvm.lround.i64.f32(
// NO__ERRNO: call {{.*}}@llvm.lround.i64.f80(
// NO__ERRNO: call {{.*}}@llvm.lround.i64.f128(
// HAS_ERRNO: call i64 @lround({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call i64 @lroundf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call i64 @lroundl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call i64 @lroundf128({{.*}}) [[NOT_READNONE]]

__builtin_nearbyint(f);  __builtin_nearbyintf(f); __builtin_nearbyintl(f); __builtin_nearbyintf128(f);

// NO__ERRNO: call {{.*}}@llvm.nearbyint.f64(
// NO__ERRNO: call {{.*}}@llvm.nearbyint.f32(
// NO__ERRNO: call {{.*}}@llvm.nearbyint.f80(
// NO__ERRNO: call {{.*}}@llvm.nearbyint.f128(
// HAS_ERRNO: call {{.*}}@llvm.nearbyint.f64(
// HAS_ERRNO: call {{.*}}@llvm.nearbyint.f32(
// HAS_ERRNO: call {{.*}}@llvm.nearbyint.f80(
// HAS_ERRNO: call {{.*}}@llvm.nearbyint.f128(

__builtin_nextafter(f,f);  __builtin_nextafterf(f,f); __builtin_nextafterl(f,f); __builtin_nextafterf128(f,f);

// NO__ERRNO: call double @nextafter({{.*}}) [[READNONE]]
// NO__ERRNO: call float @nextafterf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @nextafterl({{.*}}) [[READNONE]]
// NO__ERRNO: call fp128 @nextafterf128({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @nextafter({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @nextafterf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @nextafterl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @nextafterf128({{.*}}) [[NOT_READNONE]]

__builtin_nexttoward(f,f); __builtin_nexttowardf(f,f);__builtin_nexttowardl(f,f); __builtin_nexttowardf128(f,f);

// NO__ERRNO: call double @nexttoward({{.*}}) [[READNONE]]
// NO__ERRNO: call float @nexttowardf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @nexttowardl({{.*}}) [[READNONE]]
// NO__ERRNO: call fp128 @nexttowardf128({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @nexttoward({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @nexttowardf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @nexttowardl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @nexttowardf128({{.*}}) [[NOT_READNONE]]

__builtin_remainder(f,f);  __builtin_remainderf(f,f); __builtin_remainderl(f,f); __builtin_remainderf128(f,f);

// NO__ERRNO: call double @remainder({{.*}}) [[READNONE]]
// NO__ERRNO: call float @remainderf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @remainderl({{.*}}) [[READNONE]]
// NO__ERRNO: call fp128 @remainderf128({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @remainder({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @remainderf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @remainderl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @remainderf128({{.*}}) [[NOT_READNONE]]

__builtin_remquo(f,f,i);  __builtin_remquof(f,f,i); __builtin_remquol(f,f,i); __builtin_remquof128(f,f,i);

// NO__ERRNO: call double @remquo({{.*}}) [[NOT_READNONE]]
// NO__ERRNO: call float @remquof({{.*}}) [[NOT_READNONE]]
// NO__ERRNO: call x86_fp80 @remquol({{.*}}) [[NOT_READNONE]]
// NO__ERRNO: call fp128 @remquof128({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call double @remquo({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @remquof({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @remquol({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @remquof128({{.*}}) [[NOT_READNONE]]

__builtin_rint(f);       __builtin_rintf(f);      __builtin_rintl(f); __builtin_rintf128(f);

// NO__ERRNO: call {{.*}}@llvm.rint.f64(
// NO__ERRNO: call {{.*}}@llvm.rint.f32(
// NO__ERRNO: call {{.*}}@llvm.rint.f80(
// NO__ERRNO: call {{.*}}@llvm.rint.f128(
// HAS_ERRNO: call {{.*}}@llvm.rint.f64(
// HAS_ERRNO: call {{.*}}@llvm.rint.f32(
// HAS_ERRNO: call {{.*}}@llvm.rint.f80(
// HAS_ERRNO: call {{.*}}@llvm.rint.f128(

__builtin_round(f);      __builtin_roundf(f);     __builtin_roundl(f); __builtin_roundf128(f);

// NO__ERRNO: call {{.*}}@llvm.round.f64(
// NO__ERRNO: call {{.*}}@llvm.round.f32(
// NO__ERRNO: call {{.*}}@llvm.round.f80(
// NO__ERRNO: call {{.*}}@llvm.round.f128(
// HAS_ERRNO: call {{.*}}@llvm.round.f64(
// HAS_ERRNO: call {{.*}}@llvm.round.f32(
// HAS_ERRNO: call {{.*}}@llvm.round.f80(
// HAS_ERRNO: call {{.*}}@llvm.round.f128(

__builtin_scalbln(f,f);    __builtin_scalblnf(f,f);   __builtin_scalblnl(f,f); __builtin_scalblnf128(f,f);

// NO__ERRNO: call double @scalbln({{.*}}) [[READNONE]]
// NO__ERRNO: call float @scalblnf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @scalblnl({{.*}}) [[READNONE]]
// NO__ERRNO: call fp128 @scalblnf128({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @scalbln({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @scalblnf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @scalblnl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @scalblnf128({{.*}}) [[NOT_READNONE]]

__builtin_scalbn(f,f);     __builtin_scalbnf(f,f);    __builtin_scalbnl(f,f); __builtin_scalbnf128(f,f);

// NO__ERRNO: call double @scalbn({{.*}}) [[READNONE]]
// NO__ERRNO: call float @scalbnf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @scalbnl({{.*}}) [[READNONE]]
// NO__ERRNO: call fp128 @scalbnf128({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @scalbn({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @scalbnf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @scalbnl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @scalbnf128({{.*}}) [[NOT_READNONE]]

__builtin_sin(f);        __builtin_sinf(f);       __builtin_sinl(f); __builtin_sinf128(f);

// NO__ERRNO: call {{.*}}@llvm.sin.f64(
// NO__ERRNO: call {{.*}}@llvm.sin.f32(
// NO__ERRNO: call {{.*}}@llvm.sin.f80(
// NO__ERRNO: call {{.*}}@llvm.sin.f128(
// HAS_ERRNO: call double @sin({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @sinf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @sinl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @sinf128({{.*}}) [[NOT_READNONE]]

__builtin_sinh(f);       __builtin_sinhf(f);      __builtin_sinhl(f); __builtin_sinhf128(f);

// NO__ERRNO: call {{.*}}@llvm.sinh.f64(
// NO__ERRNO: call {{.*}}@llvm.sinh.f32(
// NO__ERRNO: call {{.*}}@llvm.sinh.f80(
// NO__ERRNO: call {{.*}}@llvm.sinh.f128(
// HAS_ERRNO: call double @sinh({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @sinhf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @sinhl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @sinhf128({{.*}}) [[NOT_READNONE]]

__builtin_sincos(f,d,d); __builtin_sincosf(f,fp,fp); __builtin_sincosl(f,l,l); __builtin_sincosf128(f,l,l);
// NO__ERRNO: [[SINCOS_F64:%.+]] = call { double, double } @llvm.sincos.f64(double %{{.+}})
// NO__ERRNO-NEXT: [[SINCOS_F64_0:%.+]] = extractvalue { double, double } [[SINCOS_F64]], 0
// NO__ERRNO-NEXT: [[SINCOS_F64_1:%.+]] = extractvalue { double, double } [[SINCOS_F64]], 1
// NO__ERRNO-NEXT: store double [[SINCOS_F64_0]], ptr %{{.+}}, align 8
// NO__ERRNO-NEXT: store double [[SINCOS_F64_1]], ptr %{{.+}}, align 8
// NO__ERRNO: [[SINCOS_F32:%.+]] = call { float, float } @llvm.sincos.f32(float %{{.+}})
// NO__ERRNO-NEXT: [[SINCOS_F32_0:%.+]] = extractvalue { float, float } [[SINCOS_F32]], 0
// NO__ERRNO-NEXT: [[SINCOS_F32_1:%.+]] = extractvalue { float, float } [[SINCOS_F32]], 1
// NO__ERRNO-NEXT: store float [[SINCOS_F32_0]], ptr %{{.+}}, align 4
// NO__ERRNO-NEXT: store float [[SINCOS_F32_1]], ptr %{{.+}}, align 4
// NO__ERRNO: [[SINCOS_F80:%.+]] = call { x86_fp80, x86_fp80 } @llvm.sincos.f80(x86_fp80 %{{.+}})
// NO__ERRNO-NEXT: [[SINCOS_F80_0:%.+]] = extractvalue { x86_fp80, x86_fp80 } [[SINCOS_F80]], 0
// NO__ERRNO-NEXT: [[SINCOS_F80_1:%.+]] = extractvalue { x86_fp80, x86_fp80 } [[SINCOS_F80]], 1
// NO__ERRNO-NEXT: store x86_fp80 [[SINCOS_F80_0]], ptr %{{.+}}, align 16
// NO__ERRNO-NEXT: store x86_fp80 [[SINCOS_F80_1]], ptr %{{.+}}, align 16
// NO__ERRNO: [[SINCOS_F128:%.+]] = call { fp128, fp128 } @llvm.sincos.f128(fp128 %{{.+}})
// NO__ERRNO-NEXT: [[SINCOS_F128_0:%.+]] = extractvalue { fp128, fp128 } [[SINCOS_F128]], 0
// NO__ERRNO-NEXT: [[SINCOS_F128_1:%.+]] = extractvalue { fp128, fp128 } [[SINCOS_F128]], 1
// NO__ERRNO-NEXT: store fp128 [[SINCOS_F128_0]], ptr %{{.+}}, align 16
// NO__ERRNO-NEXT: store fp128 [[SINCOS_F128_1]], ptr %{{.+}}, align 16
// HAS_ERRNO: call void @sincos({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call void @sincosf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call void @sincosl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call void @sincosf128({{.*}}) [[NOT_READNONE]]

__builtin_sincospi(f,d,d); __builtin_sincospif(f,fp,fp); __builtin_sincospil(f,l,l);
// NO__ERRNO: [[SINCOSPI_F64:%.+]] = call { double, double } @llvm.sincospi.f64(double %{{.+}})
// NO__ERRNO-NEXT: [[SINCOSPI_F64_0:%.+]] = extractvalue { double, double } [[SINCOSPI_F64]], 0
// NO__ERRNO-NEXT: [[SINCOSPI_F64_1:%.+]] = extractvalue { double, double } [[SINCOSPI_F64]], 1
// NO__ERRNO-NEXT: store double [[SINCOSPI_F64_0]], ptr %{{.+}}, align 8
// NO__ERRNO-NEXT: store double [[SINCOSPI_F64_1]], ptr %{{.+}}, align 8
// NO__ERRNO: [[SINCOSPI_F32:%.+]] = call { float, float } @llvm.sincospi.f32(float %{{.+}})
// NO__ERRNO-NEXT: [[SINCOSPI_F32_0:%.+]] = extractvalue { float, float } [[SINCOSPI_F32]], 0
// NO__ERRNO-NEXT: [[SINCOSPI_F32_1:%.+]] = extractvalue { float, float } [[SINCOSPI_F32]], 1
// NO__ERRNO-NEXT: store float [[SINCOSPI_F32_0]], ptr %{{.+}}, align 4
// NO__ERRNO-NEXT: store float [[SINCOSPI_F32_1]], ptr %{{.+}}, align 4
// NO__ERRNO: [[SINCOSPI_F80:%.+]] = call { x86_fp80, x86_fp80 } @llvm.sincospi.f80(x86_fp80 %{{.+}})
// NO__ERRNO-NEXT: [[SINCOSPI_F80_0:%.+]] = extractvalue { x86_fp80, x86_fp80 } [[SINCOSPI_F80]], 0
// NO__ERRNO-NEXT: [[SINCOSPI_F80_1:%.+]] = extractvalue { x86_fp80, x86_fp80 } [[SINCOSPI_F80]], 1
// NO__ERRNO-NEXT: store x86_fp80 [[SINCOSPI_F80_0]], ptr %{{.+}}, align 16
// NO__ERRNO-NEXT: store x86_fp80 [[SINCOSPI_F80_1]], ptr %{{.+}}, align 16
// HAS_ERRNO: call void @sincospi({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call void @sincospif({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call void @sincospil({{.*}}) [[NOT_READNONE]]

__builtin_sqrt(f);       __builtin_sqrtf(f);      __builtin_sqrtl(f); __builtin_sqrtf128(f);

// NO__ERRNO: call {{.*}}@llvm.sqrt.f64(
// NO__ERRNO: call {{.*}}@llvm.sqrt.f32(
// NO__ERRNO: call {{.*}}@llvm.sqrt.f80(
// NO__ERRNO: call {{.*}}@llvm.sqrt.f128(
// HAS_ERRNO: call double @sqrt({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @sqrtf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @sqrtl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @sqrtf128({{.*}}) [[NOT_READNONE]]

__builtin_tan(f);        __builtin_tanf(f);       __builtin_tanl(f); __builtin_tanf128(f);

// NO__ERRNO: call {{.*}}@llvm.tan.f64(
// NO__ERRNO: call {{.*}}@llvm.tan.f32(
// NO__ERRNO: call {{.*}}@llvm.tan.f80(
// NO__ERRNO: call {{.*}}@llvm.tan.f128(
// HAS_ERRNO: call double @tan({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @tanf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @tanl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @tanf128({{.*}}) [[NOT_READNONE]]

__builtin_tanh(f);       __builtin_tanhf(f);      __builtin_tanhl(f); __builtin_tanhf128(f);

// NO__ERRNO: call {{.*}}@llvm.tanh.f64(
// NO__ERRNO: call {{.*}}@llvm.tanh.f32(
// NO__ERRNO: call {{.*}}@llvm.tanh.f80(
// NO__ERRNO: call {{.*}}@llvm.tanh.f128(
// HAS_ERRNO: call double @tanh({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @tanhf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @tanhl({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @tanhf128({{.*}}) [[NOT_READNONE]]

__builtin_tgamma(f);     __builtin_tgammaf(f);    __builtin_tgammal(f); __builtin_tgammaf128(f);

// NO__ERRNO: call double @tgamma({{.*}}) [[READNONE]]
// NO__ERRNO: call float @tgammaf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @tgammal({{.*}}) [[READNONE]]
// NO__ERRNO: call fp128 @tgammaf128({{.*}}) [[READNONE]]
// HAS_ERRNO: call double @tgamma({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @tgammaf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @tgammal({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call fp128 @tgammaf128({{.*}}) [[NOT_READNONE]]

__builtin_trunc(f);      __builtin_truncf(f);     __builtin_truncl(f); __builtin_truncf128(f);

// NO__ERRNO: call {{.*}}@llvm.trunc.f64(
// NO__ERRNO: call {{.*}}@llvm.trunc.f32(
// NO__ERRNO: call {{.*}}@llvm.trunc.f80(
// NO__ERRNO: call {{.*}}@llvm.trunc.f128(
// HAS_ERRNO: call {{.*}}@llvm.trunc.f64(
// HAS_ERRNO: call {{.*}}@llvm.trunc.f32(
// HAS_ERRNO: call {{.*}}@llvm.trunc.f80(
// HAS_ERRNO: call {{.*}}@llvm.trunc.f128(
};

// NO__ERRNO-DAG: attributes [[NOT_READNONE]] = { nounwind }
// NO__ERRNO-DAG: attributes [[PURE]] = { nounwind willreturn memory(read) }
// NO__ERRNO-DAG: attributes [[READNONE]] = { nounwind willreturn memory(none) }
// HAS_ERRNO-DAG: attributes [[NOT_READNONE]] = { nounwind }
// HAS_ERRNO-DAG: attributes [[PURE]] = { nounwind willreturn memory(read) }
// HAS_ERRNO-DAG: attributes [[READNONE]] = { nounwind willreturn memory(none) }


