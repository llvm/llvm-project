// REQUIRES: aarch64-registered-target

// RUN: %clang_cc1 -triple arm64ec-pc-windows-msvc -target-feature +neon \
// RUN:   -O2 -disable-llvm-passes -fopenmp -ffast-math -emit-llvm %s -o - \
// RUN:   | FileCheck %s

// The Arm64EC ABI does not pass vectors the way the AAPCS64 VFABI variants
// expect, so the intrinsic is kept and no mapping is emitted.
#pragma omp declare simd notinbranch
double sin(double);

double test(double x) { return sin(x); }

// CHECK-LABEL: define{{.*}} double @test(
// CHECK: call{{.*}} double @llvm.sin.f64(
// CHECK-NOT: vector-function-abi-variant
