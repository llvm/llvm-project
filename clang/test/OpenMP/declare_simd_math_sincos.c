// REQUIRES: x86-registered-target

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -disable-llvm-passes \
// RUN:   -fopenmp -ffast-math -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefixes=CHECK,FAST --implicit-check-not=@_ZGV
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -disable-llvm-passes \
// RUN:   -fopenmp -fmath-errno -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefixes=CHECK,ERRNO --implicit-check-not=@_ZGV

// glibc annotates sincos with declare simd. Keep the usual lowering even
// when errno requires a libcall, without creating a void vector variant.
#pragma omp declare simd notinbranch
void sincos(double, double *, double *);

void test(double x, double *s, double *c) { sincos(x, s, c); }

#pragma omp declare simd notinbranch
void free(void *);
void release(void *p) { free(p); }

// CHECK-NOT: @llvm.compiler.used
// CHECK-LABEL: define{{.*}} void @test(
// FAST: call{{.*}} @llvm.sincos.f64(
// ERRNO: call void @sincos(
// CHECK-LABEL: define{{.*}} void @release(
// CHECK: call void @free(
// CHECK-NOT: vector-function-abi-variant
