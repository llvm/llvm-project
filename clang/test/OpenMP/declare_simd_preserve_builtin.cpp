// REQUIRES: x86-registered-target

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -ffast-math -fopenmp \
// RUN:   -emit-llvm %s -o - | FileCheck %s

extern "C" {
double sqrt(double);

#pragma omp declare simd notinbranch
double sqrt(double);
}

double test(double x) { return sqrt(x); }

// The call is kept as a libcall, so the vectorizer can replace it with the
// vector variant, instead of being folded into llvm.sqrt.
// CHECK-LABEL: define{{.*}}@_Z4testd(
// CHECK: call{{.*}}double @sqrt(double{{.*}}) #[[MAPPED:[0-9]+]]
// CHECK-NOT: llvm.sqrt
// CHECK-DAG: attributes #[[MAPPED]] = {{.*}}"vector-function-abi-variant"="_ZGVbN2v_sqrt"
