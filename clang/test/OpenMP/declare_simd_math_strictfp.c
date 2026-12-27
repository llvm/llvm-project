// REQUIRES: x86-registered-target

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -disable-llvm-passes \
// RUN:   -fopenmp -ffp-exception-behavior=strict -emit-llvm %s -o - \
// RUN:   | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -disable-llvm-passes \
// RUN:   -fopenmp -ffast-math -msoft-float -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefix=NOIMPLICIT
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -disable-llvm-passes \
// RUN:   -fopenmp -ffast-math -target-feature +soft-float -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefix=NOIMPLICIT
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -disable-llvm-passes \
// RUN:   -fopenmp -ffast-math -no-implicit-float -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefix=NOIMPLICIT

// A vector variant call is not strictfp, so a constrained-FP caller keeps the
// constrained intrinsic instead of a mapped libcall.
#pragma omp declare simd notinbranch
double sin(double);

double test(double x) { return sin(x); }

// CHECK-LABEL: define{{.*}} double @test(
// CHECK: call{{.*}} double @llvm.experimental.constrained.sin.f64(
// CHECK-NOT: vector-function-abi-variant

// NOIMPLICIT-NOT: @llvm.compiler.used
// NOIMPLICIT-LABEL: define{{.*}} double @test(
// NOIMPLICIT: call{{.*}} double @llvm.sin.f64(
// NOIMPLICIT-NOT: vector-function-abi-variant
