// REQUIRES: x86-registered-target

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -target-feature +avx2 \
// RUN:   -O2 -disable-llvm-passes -fopenmp -ffast-math -emit-llvm %s -o - \
// RUN:   | FileCheck %s

#pragma omp declare simd notinbranch
double sin(double);

// The AVX2 symbol has the wrong type. The AVX variant has the same VF
// and can still be used.
float _ZGVdN4v_sin(double x) { return (float)x; }
double test(double x) { return sin(x); }

// CHECK: @llvm.compiler.used = appending global [2 x ptr] [ptr @_ZGVbN2v_sin, ptr @_ZGVcN4v_sin]
// CHECK-LABEL: define{{.*}} double @test(
// CHECK: call{{.*}} double @sin({{.*}}) #[[MAPPED:[0-9]+]]
// CHECK: declare <4 x double> @_ZGVcN4v_sin(<4 x double>)
// CHECK: attributes #[[MAPPED]] = {{.*}}"vector-function-abi-variant"="_ZGVbN2v_sin,_ZGVcN4v_sin"
