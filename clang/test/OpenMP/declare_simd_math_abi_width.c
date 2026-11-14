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

// A simdlen wider than the variant ISA's register width is only usable when
// the caller splits the vector across registers of the variant's width too.
#pragma omp declare simd notinbranch simdlen(4)
double sin(double);

double test(double x) { return sin(x); }

// On an AVX2 caller the 256-bit <4 x double> fits one ymm register, so the
// AVX2 variant is kept. The SSE variant is dropped: its 256-bit return does
// not fit a single xmm register.
// AVX2-LABEL: define{{.*}} double @test(
// AVX2: call{{.*}} double @sin({{.*}}) #[[MAPPED:[0-9]+]]
// AVX2-DAG: attributes #[[MAPPED]] = {{.*}}"vector-function-abi-variant"="_ZGVdN4v_sin"
// AVX2-NOT: _ZGVbN4v_sin

// On an SSE caller the <4 x double> return would need a hidden sret pointer in
// the SysV VFABI, which does not match LLVM's two-register return lowering, so
// no variant is usable and no mapping is emitted.
// SSE-LABEL: define{{.*}} double @test(
// SSE: call{{.*}} double @sin(
// SSE-NOT: vector-function-abi-variant
// SSE-NOT: @llvm.compiler.used

// The Windows and UEFI x86 calling conventions do not match the SysV VFABI
// variants, so the intrinsic is kept and no mapping is emitted.
// WIN-LABEL: define{{.*}} double @test(
// WIN: call{{.*}} double @llvm.sin.f64(
// WIN-NOT: vector-function-abi-variant
// UEFI-LABEL: define{{.*}} double @test(
// UEFI: call{{.*}} double @llvm.sin.f64(
// UEFI-NOT: vector-function-abi-variant
