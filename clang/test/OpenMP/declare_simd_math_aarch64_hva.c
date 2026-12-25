// REQUIRES: aarch64-registered-target

// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -target-feature +neon \
// RUN:   -O2 -disable-llvm-passes -fopenmp -ffast-math -emit-llvm %s -o - \
// RUN:   | FileCheck %s --implicit-check-not=vector-function-abi-variant

// AAPCS64 passes at most four 128-bit vector registers (an HVA), so an
// Advanced SIMD variant wider than 512 bits has no matching ABI.
#pragma omp declare simd notinbranch simdlen(8)
double sin(double);
#pragma omp declare simd notinbranch simdlen(16)
double cos(double);

double test_8(double x) { return sin(x); }
double test_16(double x) { return cos(x); }

// The two HVAs use v0-v7. A preceding uniform double would leave only
// three registers for the last HVA.
#pragma omp declare simd notinbranch simdlen(8)
double pow(double, double);
#pragma omp declare simd notinbranch simdlen(8) uniform(x)
double fma(double x, double y, double z);
double fits(double x, double y) { return pow(x, y); }
double split(double x, double y, double z) { return fma(x, y, z); }

#pragma omp declare simd notinbranch simdlen(2)
long double sinl(long double);
long double wide(long double x) { return sinl(x); }

// CHECK: @llvm.compiler.used = appending global [2 x ptr] [ptr @_ZGVnN8v_sin, ptr @_ZGVnN8vv_pow]

// <8 x double> is 512 bits, four registers: kept.
// CHECK-LABEL: define{{.*}} double @test_8(
// CHECK: call{{.*}} double @sin({{.*}}) #[[MAPPED:[0-9]+]]

// <16 x double> is 1024 bits, beyond the HVA limit: no vector declaration is
// created and no mapping names it.
// CHECK-LABEL: define{{.*}} double @test_16(
// CHECK: call{{.*}} double @llvm.cos.f64(
// CHECK-LABEL: define{{.*}} double @fits(
// CHECK: call{{.*}} double @pow({{.*}}) #[[POW:[0-9]+]]
// CHECK-LABEL: define{{.*}} double @split(
// CHECK: call{{.*}} double @llvm.fma.f64(
// CHECK-LABEL: define{{.*}} fp128 @wide(
// CHECK: call{{.*}} fp128 @llvm.sin.f128(
// CHECK: declare aarch64_vector_pcs <8 x double> @_ZGVnN8v_sin(<8 x double>)
// CHECK: attributes #[[MAPPED]] = {{.*}}"vector-function-abi-variant"="_ZGVnN8v_sin"
// CHECK: attributes #[[POW]] = {{.*}}"vector-function-abi-variant"="_ZGVnN8vv_pow"
