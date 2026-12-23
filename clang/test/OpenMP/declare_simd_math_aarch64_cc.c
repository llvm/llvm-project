// REQUIRES: aarch64-registered-target

// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -target-feature +neon \
// RUN:   -O2 -disable-llvm-passes -fopenmp -ffast-math -emit-llvm %s -o - \
// RUN:   | FileCheck %s

// An existing _ZGVn* declaration that uses the C calling convention instead of
// the AAPCS64 vector PCS is not reused, so no mapping names it.
#pragma omp declare simd notinbranch
double sin(double);

typedef double v2df __attribute__((vector_size(16)));
v2df _ZGVnN2v_sin(v2df x) { return x; }

double test(double x) { return sin(x); }

// CHECK-LABEL: define{{.*}} double @test(
// CHECK: call{{.*}} double @llvm.sin.f64(
// CHECK-NOT: vector-function-abi-variant
