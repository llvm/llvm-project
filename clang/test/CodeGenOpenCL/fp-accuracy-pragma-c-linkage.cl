// RUN: %clang_cc1 -disable-llvm-passes -triple spir -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -disable-llvm-passes -triple spir -cl-std=clc++ -emit-llvm -o - %s | FileCheck %s

// Check that a sqrt declared without the overloadable attribute, or as
// extern "C" in C++ for OpenCL, is not treated as the OpenCL sqrt function, and
// gets no accuracy.

#ifdef __cplusplus
extern "C"
#endif
float sqrt(float);

// CHECK-LABEL: define {{.*}}sqrt_c_linkage
// CHECK: call{{.*}} float @sqrt(float noundef %{{.*}}) #{{[0-9]+}}{{$}}
// CHECK: call{{.*}} float @sqrt(float noundef %{{.*}}) #{{[0-9]+}}{{$}}
float sqrt_c_linkage(float x) {
  float r = sqrt(x);
  {
#pragma clang fp accuracy(2)
    r += sqrt(x);
  }
  return r;
}
