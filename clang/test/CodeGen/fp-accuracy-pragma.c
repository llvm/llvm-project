// RUN: %clang_cc1 -triple x86_64 -emit-llvm -o - %s | FileCheck --check-prefixes=CHECK,NOERRNO %s
// RUN: %clang_cc1 -triple x86_64 -fmath-errno -emit-llvm -o - %s | FileCheck --check-prefixes=CHECK,ERRNO %s
// RUN: %clang_cc1 -triple x86_64 -ffast-math -emit-llvm -o - %s | FileCheck --check-prefix=FAST %s

// Check that '#pragma clang fp accuracy' attaches !fpmath to division and
// square root.

typedef float float4 __attribute__((ext_vector_type(4)));
typedef double double2 __attribute__((vector_size(16)));
typedef double double4 __attribute__((ext_vector_type(4)));
typedef long double ldouble2 __attribute__((ext_vector_type(2)));
typedef float float3 __attribute__((ext_vector_type(3)));
typedef float float16 __attribute__((ext_vector_type(16)));
typedef int int4 __attribute__((ext_vector_type(4)));

float sqrtf(float);

// CHECK-LABEL: @no_pragma(
// CHECK: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// FAST-LABEL: @no_pragma(
// FAST: fdiv reassoc nnan ninf nsz arcp afn float %{{.*}}, %{{[^ ,]+}}{{$}}
float no_pragma(float x, float y) {
  return x / y;
}

// CHECK-LABEL: @div_float(
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5:[0-9]+]]
// FAST-LABEL: @div_float(
// FAST: fdiv reassoc nnan ninf nsz arcp afn float %{{.*}}, %{{.*}}, !fpmath ![[FAST_ACC2_5:[0-9]+]]
float div_float(float x, float y) {
#pragma clang fp accuracy(2.5)
  return x / y;
}

// CHECK-LABEL: @rcp_float(
// CHECK: fdiv float 1.000000e+00, %{{.*}}, !fpmath ![[ACC2_5]]
float rcp_float(float x) {
#pragma clang fp accuracy(2.5)
  return 1.0f / x;
}

// The explicit accuracy applies to all floating-point types.
// CHECK-LABEL: @div_double(
// CHECK: fdiv double %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
double div_double(double x, double y) {
#pragma clang fp accuracy(2.5)
  return x / y;
}

// CHECK-LABEL: @div_long_double(
// CHECK: fdiv x86_fp80 %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
long double div_long_double(long double x, long double y) {
#pragma clang fp accuracy(2.5)
  return x / y;
}

// CHECK-LABEL: @div_assign(
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC1:[0-9]+]]
void div_assign(float *x, float y) {
#pragma clang fp accuracy(1)
  *x /= y;
}

// CHECK-LABEL: @div_vector(
// CHECK: fdiv <2 x double> %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
// CHECK: fdiv <4 x float> %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
float4 div_vector(float4 x, float4 y, double2 *a, double2 b) {
#pragma clang fp accuracy(2.5)
  *a = *a / b;
  return x / y;
}

// CHECK-LABEL: @div_vector_scalar(
// CHECK: fdiv <4 x float> %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
float4 div_vector_scalar(float4 x, float y) {
#pragma clang fp accuracy(2.5)
  return x / y;
}

// CHECK-LABEL: @div_scalar_vector(
// CHECK: fdiv <4 x float> %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
float4 div_scalar_vector(float x, float4 y) {
#pragma clang fp accuracy(2.5)
  return x / y;
}

// CHECK-LABEL: @div_vector_assign(
// CHECK: fdiv <4 x float> %{{.*}}, %{{.*}}, !fpmath ![[ACC1]]
// CHECK: fdiv <4 x float> %{{.*}}, %{{.*}}, !fpmath ![[ACC1]]
void div_vector_assign(float4 *x, float4 y, float z) {
#pragma clang fp accuracy(1)
  *x /= y;
  *x /= z;
}

// CHECK-LABEL: @div_vector_sizes(
// CHECK: fdiv <3 x float> %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
// CHECK: fdiv <16 x float> %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
// CHECK: fdiv <4 x double> %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
// CHECK: fdiv <2 x x86_fp80> %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
void div_vector_sizes(float3 *a, float16 *b, double4 *c, ldouble2 *d) {
#pragma clang fp accuracy(2.5)
  *a = *a / *a;
  *b = *b / *b;
  *c = *c / *c;
  *d = *d / *d;
}

// CHECK-LABEL: @div_vector_no_pragma(
// CHECK: fdiv <4 x float> %{{.*}}, %{{[^ ,]+}}{{$}}
float4 div_vector_no_pragma(float4 x, float4 y) {
  return x / y;
}

// CHECK-LABEL: @div_vector_correctly_rounded(
// CHECK: fdiv <4 x float> %{{.*}}, %{{[^ ,]+}}{{$}}
// CHECK: fdiv <4 x float> %{{.*}}, %{{[^ ,]+}}{{$}}
float4 div_vector_correctly_rounded(float4 x, float4 y) {
  float4 r;
  {
#pragma clang fp accuracy(0)
    r = x / y;
  }
  {
#pragma clang fp accuracy(default)
    r += x / y;
  }
  return r;
}

// CHECK-LABEL: @div_vector_reciprocal(
// CHECK: fdiv arcp <4 x float> splat (float 1.000000e+00), %{{.*}}, !fpmath ![[ACC2_5]]
float4 div_vector_reciprocal(float4 x) {
#pragma clang fp reciprocal(on) accuracy(2.5)
  return 1.0f / x;
}

// Integer vector division is unaffected.
// CHECK-LABEL: @div_int_vector(
// CHECK: sdiv <4 x i32> %{{.*}}, %{{[^ ,]+}}{{$}}
int4 div_int_vector(int4 x, int4 y) {
#pragma clang fp accuracy(2.5)
  return x / y;
}

// Constant-folded vector division does not produce an instruction.
// CHECK-LABEL: @div_vector_constant_folded(
// CHECK-NEXT: entry:
// CHECK-NEXT: ret <4 x float> splat (float f0x3EAAAAAB){{$}}
float4 div_vector_constant_folded(void) {
#pragma clang fp accuracy(2.5)
  return (float4)(1.0f) / (float4)(3.0f);
}

// CHECK-LABEL: @sqrt_vector(
// CHECK: call <4 x float> @llvm.sqrt.v4f32(<4 x float> %{{.*}}), !fpmath ![[ACC1]]
// CHECK: call <2 x double> @llvm.sqrt.v2f64(<2 x double> %{{.*}}), !fpmath ![[ACC1]]
// CHECK: call <4 x float> @llvm.sqrt.v4f32(<4 x float> %{{.*}}){{$}}
void sqrt_vector(float4 *a, double2 *b) {
  {
#pragma clang fp accuracy(1)
    *a = __builtin_elementwise_sqrt(*a);
    *b = __builtin_elementwise_sqrt(*b);
  }
  {
#pragma clang fp accuracy(0)
    *a = __builtin_elementwise_sqrt(*a);
  }
}

// CHECK-LABEL: @correctly_rounded(
// CHECK: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
float correctly_rounded(float x, float y) {
#pragma clang fp accuracy(0)
  return x / y;
}

// CHECK-LABEL: @nested(
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC1]]
// CHECK: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// CHECK: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
float nested(float x, float y) {
#pragma clang fp accuracy(2.5)
  float r = x / y;
  {
#pragma clang fp accuracy(1)
    r += x / y;
  }
  {
#pragma clang fp accuracy(default)
    r += x / y;
  }
  {
#pragma clang fp accuracy(0)
    r += x / y;
  }
  return r + x / y;
}

// Values are rounded down to a representable value.
// CHECK-LABEL: @rounding(
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC3:[0-9]+]]
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC0_5:[0-9]+]]
// CHECK: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC8192:[0-9]+]]
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACCMAX:[0-9]+]]
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACCMAX]]
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC1_5:[0-9]+]]
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC16:[0-9]+]]
float rounding(float x, float y) {
  float r;
  {
#pragma clang fp accuracy(2.9)
    r = x / y;
  }
  {
#pragma clang fp accuracy(3u)
    r += x / y;
  }
  {
#pragma clang fp accuracy(0.6)
    r += x / y;
  }
  {
#pragma clang fp accuracy(0.4)
    r += x / y;
  }
  {
#pragma clang fp accuracy(8192.0f)
    r += x / y;
  }
  {
#pragma clang fp accuracy(1e30)
    r += x / y;
  }
  {
#pragma clang fp accuracy(18446744073709551615)
    r += x / y;
  }
  {
#pragma clang fp accuracy(0x1.8p0)
    r += x / y;
  }
  {
#pragma clang fp accuracy(0x10)
    r += x / y;
  }
  return r;
}

// CHECK-LABEL: @with_reciprocal(
// CHECK: fdiv arcp float %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
float with_reciprocal(float x, float y) {
#pragma clang fp reciprocal(on) accuracy(2.5)
  return x / y;
}

// CHECK-LABEL: @float_control_push_pop(
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC1]]
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC1]]
#pragma float_control(push)
#pragma clang fp accuracy(1)
float float_control_push_pop(float x, float y) {
  float r = x / y;
  {
#pragma float_control(precise, on)
#pragma clang fp accuracy(2.5)
    r += x / y;
  }
  return r + x / y;
}
#pragma float_control(pop)

// CHECK-LABEL: @after_pop(
// CHECK: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
float after_pop(float x, float y) {
  return x / y;
}

// float_control(precise, on) and optnone disable the other options, but keep
// the accuracy.
#pragma float_control(push)
#pragma clang fp accuracy(2.5) reciprocal(on)
// CHECK-LABEL: @precise_on(
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
float precise_on(float x, float y) {
#pragma float_control(precise, on)
  return x / y;
}

// CHECK-LABEL: @optnone_function(
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
__attribute__((optnone)) float optnone_function(float x, float y) {
  return x / y;
}
#pragma float_control(pop)

// CHECK-LABEL: @sqrt_builtins(
// CHECK: call <4 x float> @llvm.sqrt.v4f32(<4 x float> %{{.*}}), !fpmath ![[ACC3]]
// NOERRNO: call float @llvm.sqrt.f32(float %{{.*}}), !fpmath ![[ACC3]]
// NOERRNO: call float @llvm.sqrt.f32(float %{{.*}}), !fpmath ![[ACC3]]
// NOERRNO: call double @llvm.sqrt.f64(double %{{.*}}), !fpmath ![[ACC3]]
// ERRNO: call float @sqrtf(float noundef %{{.*}}) #{{[0-9]+}}{{$}}
// ERRNO: call float @sqrtf(float noundef %{{.*}}) #{{[0-9]+}}{{$}}
// ERRNO: call double @sqrt(double noundef %{{.*}}) #{{[0-9]+}}{{$}}
float sqrt_builtins(float x, double d, float4 v, float4 *out) {
#pragma clang fp accuracy(3)
  *out = __builtin_elementwise_sqrt(v);
  return sqrtf(x) + __builtin_sqrtf(x) + (float)__builtin_sqrt(d);
}

// CHECK-LABEL: @sqrt_no_pragma(
// NOERRNO: call float @llvm.sqrt.f32(float %{{.*}}){{$}}
float sqrt_no_pragma(float x) {
  return __builtin_sqrtf(x);
}

// Integer division is unaffected.
// CHECK-LABEL: @int_div(
// CHECK: [[DIV:%.*]] = sdiv i32 %{{.*}}, %{{[^ ,]+}}{{$}}
// CHECK: sitofp i32 [[DIV]] to float
// CHECK: [[CONV:%.*]] = sitofp i32 %{{.*}} to float
// CHECK: fdiv float [[CONV]], %{{.*}}, !fpmath ![[ACC2_5]]
float int_div(int a, int b, float y) {
#pragma clang fp accuracy(2.5)
  return (float)(a / b) + a / y;
}

// Constant-folded divisions do not produce an instruction.
// CHECK-LABEL: @constant_folded(
// CHECK-NEXT: entry:
// CHECK-NEXT: ret float f0x3EAAAAAB{{$}}
float constant_folded(void) {
#pragma clang fp accuracy(2.5)
  return 1.0f / 3.0f;
}

// Division by a constant still has the metadata.
// CHECK-LABEL: @div_by_constant(
// CHECK: fdiv float %{{.*}}, 2.000000e+00, !fpmath ![[ACC2_5]]
// CHECK: fdiv float %{{.*}}, 0.000000e+00, !fpmath ![[ACC2_5]]
float div_by_constant(float x) {
#pragma clang fp accuracy(2.5)
  return x / 2.0f + x / 0.0f;
}

#define FAST_RCP(x) ({ _Pragma("clang fp accuracy(2.5)") 1.0f / (x); })

// CHECK-LABEL: @statement_expression_macro(
// CHECK: fdiv float 1.000000e+00, %{{.*}}, !fpmath ![[ACC2_5]]
// CHECK: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
float statement_expression_macro(float x, float y) {
  return FAST_RCP(x) + x / y;
}

// CHECK-LABEL: @statement_expression_conditional(
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
// CHECK: fdiv float 1.000000e+00, %{{.*}}, !fpmath ![[ACC2_5]]
float statement_expression_conditional(int c, float x, float y) {
  return FAST_RCP(c ? x : ((void)y, x / y));
}

// CHECK-LABEL: @atomic_div(
// CHECK: atomic_op:
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
// CHECK: cmpxchg
float atomic_div(_Atomic float *x, float y) {
#pragma clang fp accuracy(2.5)
  return *x /= y;
}

// CHECK-LABEL: @mixed_precision(
// CHECK: [[EXT:%.*]] = fpext float %{{.*}} to double
// CHECK: fdiv double [[EXT]], %{{.*}}, !fpmath ![[ACC2_5]]
void mixed_precision(float *x, double y) {
#pragma clang fp accuracy(2.5)
  *x /= y;
}

// File scope pragmas apply to the following functions.
#pragma clang fp accuracy(2.5)
// CHECK-LABEL: @file_scope(
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
float file_scope(float x, float y) {
  return x / y;
}
#pragma clang fp accuracy(default)

// CHECK-LABEL: @file_scope_reset(
// CHECK: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
float file_scope_reset(float x, float y) {
  return x / y;
}

// CHECK-DAG: ![[ACC2_5]] = !{float 2.500000e+00}
// CHECK-DAG: ![[ACC1]] = !{float 1.000000e+00}
// CHECK-DAG: ![[ACC3]] = !{float 3.000000e+00}
// CHECK-DAG: ![[ACC0_5]] = !{float 5.000000e-01}
// CHECK-DAG: ![[ACC1_5]] = !{float 1.500000e+00}
// CHECK-DAG: ![[ACC16]] = !{float 1.600000e+01}
// CHECK-DAG: ![[ACC8192]] = !{float 8.192000e+03}
// CHECK-DAG: ![[ACCMAX]] = !{float 2.048000e+04}
// FAST: ![[FAST_ACC2_5]] = !{float 2.500000e+00}
