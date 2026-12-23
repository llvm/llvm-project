// REQUIRES: x86-registered-target

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -disable-llvm-passes \
// RUN:   -fopenmp -ffast-math -target-feature +avx -target-feature +avx2 \
// RUN:   -emit-llvm %s -o - | FileCheck %s --check-prefix=AVX2
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -disable-llvm-passes \
// RUN:   -fopenmp -ffast-math -emit-llvm %s -o - | FileCheck %s --check-prefix=SSE
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -O2 -disable-llvm-passes \
// RUN:   -fopenmp -ffast-math -emit-llvm %s -o - | FileCheck %s --check-prefix=WIN
// RUN: %clang_cc1 -triple x86_64-unknown-uefi -O2 -disable-llvm-passes \
// RUN:   -fopenmp -ffast-math -emit-llvm %s -o - | FileCheck %s --check-prefix=UEFI
// RUN: %clang_cc1 -triple i386-unknown-linux-gnu -target-feature +sse2 -O2 \
// RUN:   -disable-llvm-passes -fopenmp -ffast-math -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefix=I386
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -disable-llvm-passes \
// RUN:   -fopenmp -ffast-math -target-feature +avx2 -mprefer-vector-width=128 \
// RUN:   -emit-llvm %s -o - | FileCheck %s --check-prefix=SSE

// Both the argument and the return value must fit a single register.
#pragma omp declare simd notinbranch simdlen(4)
double sin(double);
#pragma omp declare simd notinbranch simdlen(4)
int ilogb(double);

double test(double x) { return sin(x); }
int test_arg(double x) { return ilogb(x); }

// On an AVX2 caller the 256-bit <4 x double> fits one ymm register, so the
// AVX2 variant is kept. The SSE variant is dropped: its 256-bit return does
// not fit a single xmm register.
// AVX2-LABEL: define{{.*}} double @test(
// AVX2: call{{.*}} double @sin({{.*}}) #[[MAPPED:[0-9]+]]
// AVX2-LABEL: define{{.*}} i32 @test_arg(
// AVX2: call{{.*}} i32 @ilogb({{.*}}) #[[ARG:[0-9]+]]
// AVX2-DAG: attributes #[[MAPPED]] = {{.*}}"vector-function-abi-variant"="_ZGVdN4v_sin"
// AVX2-DAG: attributes #[[ARG]] = {{.*}}"vector-function-abi-variant"="_ZGVdN4v_ilogb"

// Only SSE is available with -mprefer-vector-width=128 or without AVX.
// The SSE variant returns <4 x double> through a hidden pointer, whereas
// LLVM would expect the result in two registers.
// ilogb returns <4 x i32>, but its split argument could be passed in a
// single ymm register after inlining into an AVX caller.
// SSE-NOT: @llvm.compiler.used
// SSE-LABEL: define{{.*}} double @test(
// SSE: call{{.*}} double @llvm.sin.f64(
// SSE-LABEL: define{{.*}} i32 @test_arg(
// SSE: call{{.*}} i32 @ilogb(
// SSE-NOT: vector-function-abi-variant

// I386-LABEL: define{{.*}} double @test(
// I386: call{{.*}} double @llvm.sin.f64(
// I386-NOT: vector-function-abi-variant

// The Windows and UEFI x86 calling conventions do not match the SysV VFABI
// variants, so the intrinsic is kept and no mapping is emitted.
// WIN-LABEL: define{{.*}} double @test(
// WIN: call{{.*}} double @llvm.sin.f64(
// WIN-NOT: vector-function-abi-variant
// UEFI-LABEL: define{{.*}} double @test(
// UEFI: call{{.*}} double @llvm.sin.f64(
// UEFI-NOT: vector-function-abi-variant
