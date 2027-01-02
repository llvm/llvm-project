// RUN: %clang_cc1 -disable-llvm-passes -triple spir -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -disable-llvm-passes -triple spir -cl-std=clc++ -emit-llvm -o - %s | FileCheck %s

// Test that a static sqrt does not get !fpmath.

static float __attribute__((overloadable)) sqrt(float x) { return x; }

// CHECK-LABEL: define {{.*}}sqrt_static
// CHECK: call{{.*}} float @_ZL4sqrtf({{[^!]*$}}
float sqrt_static(float x) {
  return sqrt(x);
}
