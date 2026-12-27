// REQUIRES: x86-registered-target

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -disable-llvm-passes \
// RUN:   -fopenmp -ffast-math -emit-llvm %s -o - | FileCheck %s

// A caller that cannot run the variants keeps the intrinsic, the calls from
// the other callers are annotated, so each caller only gets the variants it
// can run.
#pragma omp declare simd notinbranch
double sin(double);

__attribute__((target("no-sse2"))) double no_sse2(double x) {
  return sin(x);
}

double plain(double x) { return sin(x); }

// CHECK-LABEL: @no_sse2(
// CHECK: call{{.*}}double @llvm.sin.f64(
// CHECK-LABEL: @plain(
// CHECK: call{{.*}}double @sin({{.*}}) #[[MAPPED:[0-9]+]]
// CHECK-DAG: attributes #[[MAPPED]] = {{.*}}"vector-function-abi-variant"="_ZGVbN2v_sin"
