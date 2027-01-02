// RUN: %clang_cc1 -triple x86_64 -emit-llvm -o - %s | FileCheck --check-prefixes=CHECK,FULL %s
// RUN: %clang_cc1 -triple x86_64 -complex-range=basic -emit-llvm -o - %s | FileCheck --check-prefixes=CHECK,BASIC %s
// RUN: %clang_cc1 -triple x86_64 -complex-range=improved -emit-llvm -o - %s | FileCheck --check-prefixes=CHECK,IMPRVD %s
// RUN: %clang_cc1 -triple x86_64 -complex-range=promoted -emit-llvm -o - %s | FileCheck --check-prefixes=CHECK,PRMTD %s
// RUN: %clang_cc1 -triple x86_64 -fenable-matrix -DMATRIX -emit-llvm -o - %s | FileCheck --check-prefixes=CHECK,MATRIX %s
// RUN: %clang_cc1 -triple aarch64 -target-feature +fullfp16 -ffloat16-excess-precision=none -DNATIVE_HALF -emit-llvm -o - %s | FileCheck --check-prefixes=NATIVE-HALF %s

// Edge cases for '#pragma clang fp accuracy': complex numbers, implicit
// precision changes, matrices and strict floating point.

// Complex / real is a pair of real divisions, and both get the accuracy.
// CHECK-LABEL: @complex_div_real(
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5:[0-9]+]]
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
_Complex float complex_div_real(_Complex float a, float b) {
#pragma clang fp accuracy(2.5)
  return a / b;
}

// CHECK-LABEL: @complex_div_real_assign(
// CHECK: fdiv double %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
// CHECK: fdiv double %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
void complex_div_real_assign(_Complex double *a, double b) {
#pragma clang fp accuracy(2.5)
  *a /= b;
}

// Complex / complex is not affected: the divisions of the expansion, the
// promoted division and the library call have no !fpmath.
// CHECK-LABEL: @complex_div_complex(
// FULL: call <2 x float> @__divsc3({{.*}}) #{{[0-9]+}}{{$}}
// BASIC: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// BASIC: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// PRMTD: fdiv double %{{.*}}, %{{[^ ,]+}}{{$}}
// PRMTD: fdiv double %{{.*}}, %{{[^ ,]+}}{{$}}
_Complex float complex_div_complex(_Complex float a, _Complex float b) {
#pragma clang fp accuracy(2.5)
  return a / b;
}

// CHECK-LABEL: @complex_double_div_complex(
// FULL: call { double, double } @__divdc3({{.*}}) #{{[0-9]+}}{{$}}
// BASIC: fdiv double %{{.*}}, %{{[^ ,]+}}{{$}}
// BASIC: fdiv double %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv double %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv double %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv double %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv double %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv double %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv double %{{.*}}, %{{[^ ,]+}}{{$}}
// PRMTD: fdiv x86_fp80 %{{.*}}, %{{[^ ,]+}}{{$}}
// PRMTD: fdiv x86_fp80 %{{.*}}, %{{[^ ,]+}}{{$}}
_Complex double complex_double_div_complex(_Complex double a,
                                           _Complex double b) {
#pragma clang fp accuracy(2.5)
  return a / b;
}

// CHECK-LABEL: @real_div_complex(
// FULL: call <2 x float> @__divsc3({{.*}}) #{{[0-9]+}}{{$}}
// BASIC: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// BASIC: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// PRMTD: fdiv double %{{.*}}, %{{[^ ,]+}}{{$}}
// PRMTD: fdiv double %{{.*}}, %{{[^ ,]+}}{{$}}
_Complex float real_div_complex(float a, _Complex float b) {
#pragma clang fp accuracy(2.5)
  return a / b;
}

// CHECK-LABEL: @complex_div_complex_assign(
// FULL: call <2 x float> @__divsc3({{.*}}) #{{[0-9]+}}{{$}}
// BASIC: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// BASIC: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// PRMTD: fdiv double %{{.*}}, %{{[^ ,]+}}{{$}}
// PRMTD: fdiv double %{{.*}}, %{{[^ ,]+}}{{$}}
void complex_div_complex_assign(_Complex float *a, _Complex float b) {
#pragma clang fp accuracy(2.5)
  *a /= b;
}

// CHECK-LABEL: @complex_half_div_complex(
// FULL: call <2 x float> @__divsc3({{.*}}) #{{[0-9]+}}{{$}}
// BASIC: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// BASIC: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// IMPRVD: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// PRMTD: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// PRMTD: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
_Complex _Float16 complex_half_div_complex(_Complex _Float16 a,
                                           _Complex _Float16 b) {
#pragma clang fp accuracy(2.5)
  return a / b;
}

// CHECK-LABEL: @complex_limited_range(
// CHECK: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// CHECK: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
_Complex float complex_limited_range(_Complex float a, _Complex float b) {
#pragma STDC CX_LIMITED_RANGE ON
#pragma clang fp accuracy(2.5)
  return a / b;
}

_Complex float csqrtf(_Complex float);

// CHECK-LABEL: @complex_sqrt(
// CHECK: call <2 x float> @csqrtf({{.*}}) #{{[0-9]+}}{{$}}
_Complex float complex_sqrt(_Complex float a) {
#pragma clang fp accuracy(2.5)
  return csqrtf(a);
}

// _Float16 and __bf16 are evaluated in float on x86 by default, and the
// accuracy applies to the float division.
// CHECK-LABEL: @half_div(
// CHECK: [[EXTX:%.*]] = fpext half %{{.*}} to float
// CHECK: [[EXTY:%.*]] = fpext half %{{.*}} to float
// CHECK: fdiv float [[EXTX]], [[EXTY]], !fpmath ![[ACC2_5]]
// CHECK: fptrunc float %{{.*}} to half
// NATIVE-HALF-LABEL: @half_div(
// NATIVE-HALF: fdiv half %{{.*}}, %{{.*}}, !fpmath ![[NH_ACC2_5:[0-9]+]]
_Float16 half_div(_Float16 x, _Float16 y) {
#pragma clang fp accuracy(2.5)
  return x / y;
}

// CHECK-LABEL: @bfloat_div(
// CHECK: [[EXTX:%.*]] = fpext bfloat %{{.*}} to float
// CHECK: [[EXTY:%.*]] = fpext bfloat %{{.*}} to float
// CHECK: fdiv float [[EXTX]], [[EXTY]], !fpmath ![[ACC2_5]]
// CHECK: fptrunc float %{{.*}} to bfloat
__bf16 bfloat_div(__bf16 x, __bf16 y) {
#pragma clang fp accuracy(2.5)
  return x / y;
}

// With a wider evaluation method the division is done in the wider type.
// CHECK-LABEL: @eval_method_double(
// CHECK: fdiv double %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
// CHECK: fptrunc double %{{.*}} to float
float eval_method_double(float x, float y) {
#pragma clang fp eval_method(double)
#pragma clang fp accuracy(2.5)
  return x / y;
}

// CHECK-LABEL: @eval_method_extended(
// CHECK: fdiv x86_fp80 %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
// CHECK: fptrunc x86_fp80 %{{.*}} to float
float eval_method_extended(float x, float y) {
#pragma clang fp eval_method(extended)
#pragma clang fp accuracy(2.5)
  return x / y;
}

typedef _Float16 half4 __attribute__((ext_vector_type(4)));
typedef __bf16 bfloat4 __attribute__((ext_vector_type(4)));
typedef float float4 __attribute__((ext_vector_type(4)));

// Vectors of _Float16 and __bf16 are also evaluated in float on x86.
// CHECK-LABEL: @half_vector_div(
// CHECK: fdiv <4 x float> %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
// CHECK: fptrunc <4 x float> %{{.*}} to <4 x half>
// NATIVE-HALF-LABEL: @half_vector_div(
// NATIVE-HALF: fdiv <4 x half> %{{.*}}, %{{.*}}, !fpmath ![[NH_ACC2_5]]
half4 half_vector_div(half4 x, half4 y) {
#pragma clang fp accuracy(2.5)
  return x / y;
}

// CHECK-LABEL: @bfloat_vector_div(
// CHECK: fdiv <4 x float> %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
// CHECK: fptrunc <4 x float> %{{.*}} to <4 x bfloat>
bfloat4 bfloat_vector_div(bfloat4 x, bfloat4 y) {
#pragma clang fp accuracy(2.5)
  return x / y;
}

// CHECK-LABEL: @strict_vector_div(
// CHECK: call <4 x float> @llvm.experimental.constrained.fdiv.v4f32(<4 x float> %{{.*}}, <4 x float> %{{.*}}, metadata !"round.dynamic", metadata !"fpexcept.strict"){{.*}}, !fpmath ![[ACC2_5]]
// CHECK: call <4 x float> @llvm.experimental.constrained.sqrt.v4f32(<4 x float> %{{.*}}, metadata !"round.dynamic", metadata !"fpexcept.strict"){{.*}}, !fpmath ![[ACC2_5]]
float4 strict_vector_div(float4 x, float4 y) {
#pragma STDC FENV_ACCESS ON
#pragma clang fp accuracy(2.5)
  return x / y + __builtin_elementwise_sqrt(x);
}

// CHECK-LABEL: @eval_method_vector(
// CHECK: fdiv <4 x float> %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
float4 eval_method_vector(float4 x, float4 y) {
#pragma clang fp eval_method(double)
#pragma clang fp accuracy(2.5)
  return x / y;
}

// The accuracy also applies under strict floating-point semantics.
// CHECK-LABEL: @strict_div(
// CHECK: call float @llvm.experimental.constrained.fdiv.f32(float %{{.*}}, float %{{.*}}, metadata !"round.dynamic", metadata !"fpexcept.strict"){{.*}}, !fpmath ![[ACC2_5]]
// CHECK: call float @llvm.experimental.constrained.sqrt.f32(float %{{.*}}, metadata !"round.dynamic", metadata !"fpexcept.strict"){{.*}}, !fpmath ![[ACC2_5]]
float strict_div(float x, float y) {
#pragma STDC FENV_ACCESS ON
#pragma clang fp accuracy(2.5)
  return x / y + __builtin_sqrtf(x);
}

#ifdef MATRIX
typedef float m2x2_t __attribute__((matrix_type(2, 2)));
typedef int i2x2_t __attribute__((matrix_type(2, 2)));

// MATRIX-LABEL: @matrix_div_scalar(
// MATRIX: fdiv <4 x float> %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
void matrix_div_scalar(m2x2_t *m, float s) {
#pragma clang fp accuracy(2.5)
  *m = *m / s;
}

// MATRIX-LABEL: @matrix_int_div_scalar(
// MATRIX: sdiv <4 x i32> %{{.*}}, %{{[^ ,]+}}{{$}}
void matrix_int_div_scalar(i2x2_t *m, int s) {
#pragma clang fp accuracy(2.5)
  *m = *m / s;
}
#endif

// CHECK: ![[ACC2_5]] = !{float 2.500000e+00}
// NATIVE-HALF: ![[NH_ACC2_5]] = !{float 2.500000e+00}
