// REQUIRES: powerpc-registered-target

// RUN: %clang_cc1 -triple powerpc64le-unknown-linux-gnu -O2 \
// RUN:   -disable-llvm-passes -fopenmp -ffast-math -emit-llvm %s -o - \
// RUN:   | FileCheck %s

// Targets without a C library of declare simd variants keep the intrinsic.
#pragma omp declare simd notinbranch
double sin(double);

double test(double x) { return sin(x); }

// CHECK: call{{.*}}double @llvm.sin.f64(
// CHECK-NOT: vector-function-abi-variant
// CHECK-NOT: @llvm.compiler.used
