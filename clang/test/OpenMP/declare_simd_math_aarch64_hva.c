// REQUIRES: aarch64-registered-target

// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -target-feature +neon \
// RUN:   -O2 -disable-llvm-passes -fopenmp -ffast-math -emit-llvm %s -o - \
// RUN:   | FileCheck %s

// AAPCS64 passes at most four 128-bit vector registers (an HVA), so an
// Advanced SIMD variant wider than 512 bits has no matching ABI.
#pragma omp declare simd notinbranch simdlen(8)
double sin(double);
#pragma omp declare simd notinbranch simdlen(16)
double cos(double);

double test_8(double x) { return sin(x); }
double test_16(double x) { return cos(x); }

// <8 x double> is 512 bits, four registers: kept.
// CHECK-LABEL: define{{.*}} double @test_8(
// CHECK: call{{.*}} double @sin({{.*}}) #[[MAPPED:[0-9]+]]
// CHECK: declare aarch64_vector_pcs <8 x double> @_ZGVnN8v_sin(<8 x double>)

// <16 x double> is 1024 bits, beyond the HVA limit: no vector declaration is
// created and no mapping names it.
// CHECK-LABEL: define{{.*}} double @test_16(
// CHECK: call{{.*}} double @cos(
// CHECK-DAG: attributes #[[MAPPED]] = {{.*}}"vector-function-abi-variant"="_ZGVnN8v_sin"
// CHECK-NOT: declare{{.*}} @_ZGVnN16v_cos
// CHECK-NOT: "vector-function-abi-variant"="_ZGVnN16v
