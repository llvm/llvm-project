// REQUIRES: x86-registered-target

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -target-feature +avx2 \
// RUN:   -O2 -disable-llvm-passes -fopenmp -ffast-math -emit-llvm %s -o - \
// RUN:   | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -target-feature +avx2 \
// RUN:   -O2 -fopenmp -ffast-math -emit-llvm %s -o - | FileCheck %s --check-prefix=OPT

#pragma omp declare simd notinbranch
double sin(double);

// The AVX2 symbol has the wrong type. The AVX variant has the same VF
// and can still be used.
float _ZGVdN4v_sin(double x) { return (float)x; }
double test(double x) { return sin(x); }

// A conflicting definition after the call used to replace the declaration
// referred to by the mapping and crash LoopVectorize.
#pragma omp declare simd notinbranch
double cos(double);
void loop(double *restrict d, const double *restrict x) {
#pragma omp simd simdlen(4)
  for (int i = 0; i < 1024; ++i)
    d[i] = cos(x[i]);
}
float _ZGVdN4v_cos(double x) { return (float)x; }

// CHECK: @llvm.compiler.used = appending global [4 x ptr] [ptr @_ZGVbN2v_sin, ptr @_ZGVcN4v_sin, ptr @_ZGVbN2v_cos, ptr @_ZGVcN4v_cos]
// CHECK-LABEL: define{{.*}} double @test(
// CHECK: call{{.*}} double @sin({{.*}}) #[[MAPPED:[0-9]+]]
// CHECK-LABEL: define{{.*}} void @loop(
// CHECK: call{{.*}} double @cos({{.*}}) #[[LATE:[0-9]+]]
// CHECK: declare <4 x double> @_ZGVcN4v_sin(<4 x double>)
// CHECK-DAG: attributes #[[MAPPED]] = {{.*}}"vector-function-abi-variant"="_ZGVbN2v_sin,_ZGVcN4v_sin"
// CHECK-DAG: attributes #[[LATE]] = {{.*}}"vector-function-abi-variant"="_ZGVbN2v_cos,_ZGVcN4v_cos"

// OPT-LABEL: define{{.*}} void @loop(
// OPT: call{{.*}} <4 x double> @_ZGVcN4v_cos(
