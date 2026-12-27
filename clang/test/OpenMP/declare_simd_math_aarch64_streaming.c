// REQUIRES: aarch64-registered-target

// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -target-feature +neon \
// RUN:   -target-feature +sme -O2 -disable-llvm-passes -fopenmp -ffast-math \
// RUN:   -emit-llvm %s -o - | FileCheck %s --check-prefixes=CHECK,NEON
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -target-feature +sve \
// RUN:   -target-feature +sme -O2 -disable-llvm-passes -fopenmp -ffast-math \
// RUN:   -emit-llvm %s -o - | FileCheck %s --check-prefixes=CHECK,SVE

#pragma omp declare simd notinbranch
double sin(double);

double streaming(double x) __arm_streaming { return sin(x); }
double compatible(double x) __arm_streaming_compatible { return sin(x); }
__arm_locally_streaming double local(double x) { return sin(x); }
double plain(double x) { return sin(x); }

// CHECK-LABEL: define{{.*}} double @streaming(
// CHECK: call{{.*}} double @llvm.sin.f64(
// CHECK-LABEL: define{{.*}} double @compatible(
// CHECK: call{{.*}} double @llvm.sin.f64(
// CHECK-LABEL: define{{.*}} double @local(
// CHECK: call{{.*}} double @llvm.sin.f64(
// CHECK-LABEL: define{{.*}} double @plain(
// CHECK: call{{.*}} double @sin({{.*}}) #[[MAPPED:[0-9]+]]
// NEON: attributes #[[MAPPED]] = {{.*}}"vector-function-abi-variant"="_ZGVnN2v_sin"
// SVE: attributes #[[MAPPED]] = {{.*}}"vector-function-abi-variant"="_ZGVsMxv_sin"
