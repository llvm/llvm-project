// REQUIRES: x86-registered-target

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -disable-llvm-passes \
// RUN:   -fopenmp -fopenmp-is-target-device \
// RUN:   -fopenmp-targets=x86_64-unknown-linux-gnu -ffast-math -emit-llvm %s \
// RUN:   -o - | FileCheck %s

// Offload devices have no C library with the vector variants, the intrinsic is
// used there.
#pragma omp declare simd notinbranch
double sin(double);

#pragma omp declare target
double test(double x) { return sin(x); }
#pragma omp end declare target

// CHECK: call{{.*}}double @llvm.sin.f64(
// CHECK-NOT: vector-function-abi-variant
// CHECK-NOT: @llvm.compiler.used
