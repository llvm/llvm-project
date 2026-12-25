// REQUIRES: x86-registered-target

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -disable-llvm-passes \
// RUN:   -fopenmp -ffast-math -emit-llvm %s -o - | FileCheck %s --check-prefix=FP80
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -disable-llvm-passes \
// RUN:   -fopenmp -ffast-math -mlong-double-128 -target-feature +avx \
// RUN:   -target-feature +avx2 -emit-llvm %s -o - | FileCheck %s --check-prefix=FP128

// Element types wider than 64 bits (x86_fp80, fp128) and non-power-of-two
// vector lengths have no matching VFABI variant ABI.
#pragma omp declare simd notinbranch
long double sinl(long double);
#pragma omp declare simd notinbranch simdlen(3)
double sin(double);

long double test_l(long double x) { return sinl(x); }
double test_3(double x) { return sin(x); }

// The <2 x x86_fp80> return is irregular and wider than 64 bits per element;
// the <3 x double> length is not a power of two. Neither gets a mapping.
// FP80-NOT: @llvm.compiler.used
// FP80-LABEL: define{{.*}} x86_fp80 @test_l(
// FP80: call{{.*}} x86_fp80 @llvm.sin.f80(
// FP80-LABEL: define{{.*}} double @test_3(
// FP80: call{{.*}} double @llvm.sin.f64(
// FP80-NOT: vector-function-abi-variant

// The <2 x fp128> elements are wider than 64 bits, so no mapping even on AVX2.
// FP128-NOT: @llvm.compiler.used
// FP128-LABEL: define{{.*}} fp128 @test_l(
// FP128: call{{.*}} fp128 @llvm.sin.f128(
// FP128-LABEL: define{{.*}} double @test_3(
// FP128: call{{.*}} double @llvm.sin.f64(
// FP128-NOT: vector-function-abi-variant
