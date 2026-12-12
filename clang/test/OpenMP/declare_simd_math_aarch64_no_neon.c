// REQUIRES: aarch64-registered-target

// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -target-feature -neon \
// RUN:   -O2 -disable-llvm-passes -fopenmp -ffast-math -emit-llvm %s -o - \
// RUN:   | FileCheck %s

// The TU is built without neon, so no Advanced SIMD variants are emitted even
// for a caller that re-enables neon with a target attribute. The caller keeps
// the intrinsic instead of a libcall that would have no mapping.
#pragma omp declare simd notinbranch
double sin(double);

__attribute__((target("+neon"))) double neon_caller(double x) {
  return sin(x);
}

// CHECK-LABEL: define{{.*}} double @neon_caller(
// CHECK: call{{.*}} double @llvm.sin.f64(
// CHECK-NOT: vector-function-abi-variant
