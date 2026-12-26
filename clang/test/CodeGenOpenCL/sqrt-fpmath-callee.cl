// RUN: %clang_cc1 -disable-llvm-passes -triple spir -finclude-default-header -emit-llvm -o - %s | FileCheck --check-prefixes=CHECK,BUILTIN %s
// RUN: %clang_cc1 -disable-llvm-passes -triple spir -finclude-default-header -fno-builtin -emit-llvm -o - %s | FileCheck --check-prefixes=CHECK,NOBUILTIN %s
// RUN: %clang_cc1 -disable-llvm-passes -triple spir -finclude-default-header -fno-builtin-sqrt -emit-llvm -o - %s | FileCheck --check-prefixes=CHECK,BUILTIN %s

// Test which sqrt calls get !fpmath.

// -fno-builtin-sqrt is for the C sqrt and has no effect.
// CHECK-LABEL: @sqrt_builtin(
// BUILTIN: call{{.*}} float @_Z4sqrtf(float noundef %{{.*}}) #{{[0-9]+}}, !fpmath ![[SQRT:[0-9]+]]{{$}}
// NOBUILTIN: call{{.*}} float @_Z4sqrtf(float noundef %{{.*}}) #{{[0-9]+}}{{$}}
float sqrt_builtin(float x) {
  return sqrt(x);
}

// Block scope declaration.
// CHECK-LABEL: @sqrt_block_scope(
// BUILTIN: call{{.*}} float @_Z4sqrtf(float noundef %{{.*}}) #{{[0-9]+}}, !fpmath ![[SQRT]]{{$}}
// NOBUILTIN: call{{.*}} float @_Z4sqrtf(float noundef %{{.*}}) #{{[0-9]+}}{{$}}
float sqrt_block_scope(float x) {
  float __attribute__((overloadable)) sqrt(float);
  return sqrt(x);
}

int __attribute__((overloadable)) sqrt(int);
float __attribute__((overloadable)) sqrt(float, float);
float __attribute__((overloadable)) sqrt(long);
float __attribute__((overloadable)) sqrt(void);

// Wrong types.
// CHECK-LABEL: @sqrt_wrong_type(
// CHECK: call{{.*}} i32 @_Z4sqrti({{[^!]*$}}
// CHECK: call{{.*}} float @_Z4sqrtff({{[^!]*$}}
// CHECK: call{{.*}} float @_Z4sqrtl({{[^!]*$}}
// CHECK: call{{.*}} float @_Z4sqrtv({{[^!]*$}}
float sqrt_wrong_type(int i, float x, long l) {
  float r = sqrt(i);
  r += sqrt(x, x);
  r += sqrt(l);
  return r + sqrt();
}

// BUILTIN: ![[SQRT]] = !{float 3.000000e+00}
