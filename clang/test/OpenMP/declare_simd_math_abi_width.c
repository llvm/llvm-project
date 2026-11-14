// REQUIRES: x86-registered-target

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -disable-llvm-passes \
// RUN:   -fopenmp -ffast-math -target-feature +avx -target-feature +avx2 \
// RUN:   -emit-llvm %s -o - | FileCheck %s --check-prefix=AVX2
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -O2 -disable-llvm-passes \
// RUN:   -fopenmp -ffast-math -emit-llvm %s -o - | FileCheck %s --check-prefix=WIN

// A simdlen wider than the variant ISA's register width is only usable when
// the caller splits the vector across registers of the variant's width too.
#pragma omp declare simd notinbranch simdlen(4)
double sin(double);

double test(double x) { return sin(x); }

// On an AVX2 caller the 256-bit <4 x double> is passed in one ymm register,
// which does not match the two xmm registers the SSE variant expects, so the
// SSE variant is dropped and only the AVX2 one is kept.
// AVX2-LABEL: define{{.*}} double @test(
// AVX2: call{{.*}} double @sin({{.*}}) #[[MAPPED:[0-9]+]]
// AVX2-DAG: attributes #[[MAPPED]] = {{.*}}"vector-function-abi-variant"="_ZGVdN4v_sin"
// AVX2-NOT: _ZGVbN4v_sin

// The Windows x86 calling conventions do not match the SysV VFABI variants,
// so the intrinsic is kept and no mapping is emitted.
// WIN-LABEL: define{{.*}} double @test(
// WIN: call{{.*}} double @llvm.sin.f64(
// WIN-NOT: vector-function-abi-variant
