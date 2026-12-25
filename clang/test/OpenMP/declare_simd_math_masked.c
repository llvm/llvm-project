// REQUIRES: x86-registered-target

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -disable-llvm-passes \
// RUN:   -fopenmp -ffast-math -emit-llvm %s -o - | FileCheck %s

// The masked x86 variants pass the predicate in a target specific register,
// not in the <N x i1> parameter of the declaration, so only the unmasked
// variants are used.
#pragma omp declare simd
double sin(double);
#pragma omp declare simd inbranch
double cos(double);

void loop_sin(double *restrict d, const double *restrict x, int n) {
#pragma omp simd
  for (int i = 0; i < n; i++)
    d[i] = sin(x[i]);
}

double cos_call(double x) { return cos(x); }

// CHECK: @llvm.compiler.used = appending global [1 x ptr] [ptr @_ZGVbN2v_sin]
// CHECK-LABEL: define{{.*}} @cos_call(
// CHECK: call{{.*}} double @llvm.cos.f64(
// CHECK: "vector-function-abi-variant"="_ZGVbN2v_sin"
