// REQUIRES: aarch64-registered-target

// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -target-feature +neon \
// RUN:   -O2 -disable-llvm-passes -fopenmp -ffast-math -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefix=NEON
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -target-feature +neon \
// RUN:   -target-feature +sve -O2 -disable-llvm-passes -fopenmp -ffast-math \
// RUN:   -emit-llvm %s -o - | FileCheck %s --check-prefix=SVE

#pragma omp declare simd notinbranch
double sin(double);
#pragma omp declare simd inbranch
double cos(double);

double sin_call(double x) { return sin(x); }
double cos_call(double x) { return cos(x); }

// Neither the result nor the parameters provide a lane size.
#pragma omp declare simd notinbranch
void abort(void);
void stop(void) { abort(); }

// The Advanced SIMD vector functions are defined with the AAPCS64 vector PCS.
// NEON: declare aarch64_vector_pcs <2 x double> @_ZGVnN2v_sin(<2 x double>)
// NEON-NOT: @_ZGVnM
// NEON: call void @abort()
// NEON-DAG: attributes #{{[0-9]+}} = {{.*}}"vector-function-abi-variant"="_ZGVnN2v_sin"
// NEON-NOT: "vector-function-abi-variant"="{{[^"]*}}cos

// The SVE variants are masked and use the default calling convention.
// SVE: declare <vscale x 2 x double> @_ZGVsMxv_sin(<vscale x 2 x double>, <vscale x 2 x i1>)
// SVE: declare <vscale x 2 x double> @_ZGVsMxv_cos(<vscale x 2 x double>, <vscale x 2 x i1>)
// SVE-NOT: vector_pcs
// SVE: call void @abort()
// SVE-DAG: attributes #{{[0-9]+}} = {{.*}}"vector-function-abi-variant"="_ZGVsMxv_sin"
// SVE-DAG: attributes #{{[0-9]+}} = {{.*}}"vector-function-abi-variant"="_ZGVsMxv_cos"
