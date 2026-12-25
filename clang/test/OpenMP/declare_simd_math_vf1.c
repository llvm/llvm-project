// REQUIRES: x86-registered-target

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -disable-llvm-passes \
// RUN:   -fopenmp -ffast-math -emit-llvm %s -o - | FileCheck %s

// VF == 1 is the scalar function, it cannot be used as a vector variant.
#pragma omp declare simd notinbranch simdlen(1)
double sin(double);

double test(double x) { return sin(x); }

// CHECK-NOT: @llvm.compiler.used
// CHECK: call{{.*}}double @llvm.sin.f64(
// CHECK-NOT: vector-function-abi-variant
