// REQUIRES: x86-registered-target

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -disable-llvm-passes \
// RUN:   -fopenmp -ffast-math -emit-llvm %s -o - | FileCheck %s

// glibc annotates sincos with declare simd, but it has no vector variant (void
// return, pointer outputs), so the llvm.sincos scalar optimization is kept.
#pragma omp declare simd notinbranch
void sincos(double, double *, double *);

void test(double x, double *s, double *c) { sincos(x, s, c); }

// CHECK-LABEL: define{{.*}} void @test(
// CHECK: call{{.*}} @llvm.sincos.f64(
// CHECK-NOT: vector-function-abi-variant
