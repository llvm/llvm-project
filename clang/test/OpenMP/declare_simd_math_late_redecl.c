// REQUIRES: x86-registered-target

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -fopenmp-simd \
// RUN:   -ffast-math -emit-llvm %s -o - | FileCheck %s

// The global initializer materializes @sin before the declare simd
// redeclaration is emitted. The _ZGV* attributes must still be added to the
// already existing scalar declaration.
double sin(double);
void *global_sin = (void *)&sin;

#pragma omp declare simd notinbranch
double sin(double);

void loop_sin(double *restrict d, const double *restrict x, int n) {
#pragma omp simd
  for (int i = 0; i < n; i++)
    d[i] = sin(x[i]);
}

// CHECK: @llvm.compiler.used = appending global [1 x ptr] [ptr @_ZGVbN2v_sin]
// CHECK: declare{{.*}}double @sin({{.*}}) #[[CALLEE:[0-9]+]]
// CHECK: call{{.*}}<2 x double> @_ZGVbN2v_sin(
// CHECK-DAG: attributes #[[CALLEE]] = {{.*}}"_ZGVbN2v_sin"
