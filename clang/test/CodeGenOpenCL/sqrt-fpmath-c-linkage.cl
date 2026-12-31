// RUN: %clang_cc1 -disable-llvm-passes -triple spir -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -disable-llvm-passes -triple spir -cl-std=clc++ -emit-llvm -o - %s | FileCheck %s

// Test that a sqrt with C linkage does not get !fpmath.

#ifdef __cplusplus
extern "C"
#endif
float sqrt(float);

// CHECK-LABEL: define {{.*}}sqrt_c_linkage
// CHECK: call{{.*}} float @sqrt(float noundef %{{.*}}) #{{[0-9]+}}{{$}}
float sqrt_c_linkage(float x) {
  return sqrt(x);
}
