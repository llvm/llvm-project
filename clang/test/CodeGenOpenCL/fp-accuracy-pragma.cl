// RUN: %clang_cc1 -disable-llvm-passes -triple amdgpu-amd-amdhsa -finclude-default-header -emit-llvm -o - %s | FileCheck --check-prefixes=CHECK,DEFAULT %s
// RUN: %clang_cc1 -disable-llvm-passes -triple amdgpu-amd-amdhsa -finclude-default-header -cl-fp32-correctly-rounded-divide-sqrt -emit-llvm -o - %s | FileCheck --check-prefixes=CHECK,CRDIV %s
// RUN: %clang_cc1 -disable-llvm-passes -triple spir -finclude-default-header -emit-llvm -o - %s | FileCheck --check-prefixes=CHECK,DEFAULT %s
// RUN: %clang_cc1 -disable-llvm-passes -triple amdgpu-amd-amdhsa -finclude-default-header -fno-builtin -emit-llvm -o - %s | FileCheck --check-prefixes=NOBUILTIN %s
// RUN: %clang_cc1 -disable-llvm-passes -triple amdgpu-amd-amdhsa -finclude-default-header -fno-builtin-sqrt -emit-llvm -o - %s | FileCheck --check-prefixes=CHECK,DEFAULT %s

// Check that '#pragma clang fp accuracy' can relax or tighten the OpenCL default
// accuracy for division and sqrt.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// CHECK-LABEL: @div_default(
// DEFAULT: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[DEFAULT_DIV:[0-9]+]]
// CRDIV: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
float div_default(float x, float y) {
  return x / y;
}

// CHECK-LABEL: @div_correctly_rounded(
// CHECK: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
float div_correctly_rounded(float x, float y) {
#pragma clang fp accuracy(0)
  return x / y;
}

// CHECK-LABEL: @div_relaxed(
// CHECK: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[ACC1:[0-9]+]]
float div_relaxed(float x, float y) {
#pragma clang fp accuracy(1)
  return x / y;
}

// CHECK-LABEL: @div_reset(
// DEFAULT: fdiv float %{{.*}}, %{{.*}}, !fpmath ![[DEFAULT_DIV]]
// CRDIV: fdiv float %{{.*}}, %{{[^ ,]+}}{{$}}
float div_reset(float x, float y) {
#pragma clang fp accuracy(1)
  {
#pragma clang fp accuracy(default)
    return x / y;
  }
}

// The language default does not apply to double, but the pragma does.
// CHECK-LABEL: @div_double(
// CHECK: fdiv double %{{.*}}, %{{.*}}, !fpmath ![[ACC1]]
double div_double(double x, double y) {
#pragma clang fp accuracy(1)
  return x / y;
}

// CHECK-LABEL: @div_half(
// CHECK: fdiv half %{{.*}}, %{{.*}}, !fpmath ![[ACC2:[0-9]+]]
half div_half(half x, half y) {
#pragma clang fp accuracy(2)
  return x / y;
}

// CHECK-LABEL: @div_vector(
// CHECK: fdiv <4 x float> %{{.*}}, %{{[^ ,]+}}{{$}}
float4 div_vector(float4 x, float4 y) {
#pragma clang fp accuracy(0)
  return x / y;
}

// CHECK-LABEL: @div_vector_default(
// DEFAULT: fdiv <4 x float> %{{.*}}, %{{.*}}, !fpmath ![[DEFAULT_DIV]]
// CRDIV: fdiv <4 x float> %{{.*}}, %{{[^ ,]+}}{{$}}
float4 div_vector_default(float4 x, float4 y) {
  return x / y;
}

// CHECK-LABEL: @div_vector_relaxed(
// CHECK: fdiv <3 x float> %{{.*}}, %{{.*}}, !fpmath ![[ACC1]]
// CHECK: fdiv <2 x double> %{{.*}}, %{{.*}}, !fpmath ![[ACC1]]
// CHECK: fdiv <4 x float> %{{.*}}, %{{.*}}, !fpmath ![[ACC1]]
float4 div_vector_relaxed(float4 x, float4 y, float3 *a, double2 *b) {
#pragma clang fp accuracy(1)
  *a = *a / x.xyz;
  *b /= convert_double2(x.xy);
  return x / y;
}

// CHECK-LABEL: @div_half_vector(
// CHECK: fdiv <4 x half> %{{.*}}, %{{.*}}, !fpmath ![[ACC2]]
half4 div_half_vector(half4 x, half4 y) {
#pragma clang fp accuracy(2)
  return x / y;
}

// CHECK-LABEL: @native_recip_vector(
// CHECK: fdiv <4 x float> splat (float 1.000000e+00), %{{.*}}, !fpmath ![[ACC2]]
float4 native_recip_vector(float4 x) {
#pragma clang fp accuracy(2)
  return 1.0f / x;
}

// With -fno-builtin, sqrt is an ordinary function and gets no accuracy.
// -fno-builtin-sqrt names the C library function, and has no effect.
// CHECK-LABEL: @sqrt_default(
// DEFAULT: call{{.*}} float @_Z4sqrtf(float noundef %{{.*}}) #{{[0-9]+}}, !fpmath ![[DEFAULT_SQRT:[0-9]+]]{{$}}
// CRDIV: call{{.*}} float @_Z4sqrtf(float noundef %{{.*}}) #{{[0-9]+}}{{$}}
// NOBUILTIN-LABEL: @sqrt_default(
// NOBUILTIN: call{{.*}} float @_Z4sqrtf(float noundef %{{.*}}) #{{[0-9]+}}{{$}}
float sqrt_default(float x) {
  return sqrt(x);
}

// CHECK-LABEL: @sqrt_correctly_rounded(
// CHECK: call{{.*}} <2 x float> @_Z4sqrtDv2_f(<2 x float> noundef %{{.*}}) #{{[0-9]+}}{{$}}
// CHECK: call{{.*}} float @_Z4sqrtf(float noundef %{{.*}}) #{{[0-9]+}}{{$}}
float sqrt_correctly_rounded(float x, float2 *v) {
#pragma clang fp accuracy(0)
  *v = sqrt(*v);
  return sqrt(x);
}

// CHECK-LABEL: @sqrt_relaxed(
// CHECK: call{{.*}} float @_Z4sqrtf(float noundef %{{.*}}) #{{[0-9]+}}, !fpmath ![[ACC2]]{{$}}
// CHECK: call float @llvm.sqrt.f32(float %{{.*}}), !fpmath ![[ACC2]]{{$}}
// NOBUILTIN-LABEL: @sqrt_relaxed(
// NOBUILTIN: call{{.*}} float @_Z4sqrtf(float noundef %{{.*}}) #{{[0-9]+}}{{$}}
// NOBUILTIN: call float @llvm.sqrt.f32(float %{{.*}}), !fpmath !{{[0-9]+}}{{$}}
float sqrt_relaxed(float x) {
#pragma clang fp accuracy(2)
  return sqrt(x) + __builtin_elementwise_sqrt(x);
}

// CHECK-LABEL: @sqrt_vector_relaxed(
// CHECK: call{{.*}} <4 x float> @_Z4sqrtDv4_f(<4 x float> noundef %{{.*}}) #{{[0-9]+}}, !fpmath ![[ACC2]]{{$}}
// CHECK: call <4 x float> @llvm.sqrt.v4f32(<4 x float> %{{.*}}), !fpmath ![[ACC2]]{{$}}
// CHECK: call{{.*}} <2 x double> @_Z4sqrtDv2_d(<2 x double> noundef %{{.*}}) #{{[0-9]+}}, !fpmath ![[ACC2]]{{$}}
float4 sqrt_vector_relaxed(float4 x, double2 *d) {
#pragma clang fp accuracy(2)
  float4 r = sqrt(x) + __builtin_elementwise_sqrt(x);
  *d = sqrt(*d);
  return r;
}

// CHECK-LABEL: @sqrt_double(
// CHECK: call{{.*}} double @_Z4sqrtd(double noundef %{{.*}}) #{{[0-9]+}}, !fpmath ![[ACC1]]{{$}}
double sqrt_double(double x) {
#pragma clang fp accuracy(1)
  return sqrt(x);
}

// A block scope declaration of sqrt is still the OpenCL sqrt function.
// CHECK-LABEL: @sqrt_block_scope(
// CHECK: call{{.*}} float @_Z4sqrtf(float noundef %{{.*}}) #{{[0-9]+}}, !fpmath ![[ACC2]]{{$}}
float sqrt_block_scope(float x) {
  float __attribute__((overloadable)) sqrt(float);
  {
#pragma clang fp accuracy(2)
    return sqrt(x);
  }
}

int __attribute__((overloadable)) sqrt(int);
float __attribute__((overloadable)) sqrt(float, float);
float __attribute__((overloadable)) sqrt(long);
float __attribute__((overloadable)) sqrt(void);

// Other functions named sqrt are not affected.
// CHECK-LABEL: @sqrt_wrong_type(
// CHECK: call{{.*}} i32 @_Z4sqrti({{[^!]*$}}
// CHECK: call{{.*}} float @_Z4sqrtff({{[^!]*$}}
// CHECK: call{{.*}} float @_Z4sqrtl({{[^!]*$}}
// CHECK: call{{.*}} float @_Z4sqrtv({{[^!]*$}}
float sqrt_wrong_type(int i, float x, long l) {
#pragma clang fp accuracy(2)
  float r = sqrt(i);
  r += sqrt(x, x);
  r += sqrt(l);
  return r + sqrt();
}

// DEFAULT-DAG: ![[DEFAULT_DIV]] = !{float 2.500000e+00}
// DEFAULT-DAG: ![[DEFAULT_SQRT]] = !{float 3.000000e+00}
// CHECK-DAG: ![[ACC1]] = !{float 1.000000e+00}
// CHECK-DAG: ![[ACC2]] = !{float 2.000000e+00}
