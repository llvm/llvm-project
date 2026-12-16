// REQUIRES: aarch64-registered-target

// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -target-feature +neon \
// RUN:   -fopenmp-simd -verify -emit-llvm %s -o - | FileCheck %s

// Taking the address of sin emits the first declaration. Later declarations
// must not diagnose the earlier simdlen clauses again.
#pragma omp declare simd simdlen(1) // expected-warning {{the clause simdlen(1) has no effect}}
double sin(double);
void *p = &sin;

#pragma omp declare simd simdlen(3) // expected-warning {{the value specified in simdlen must be a power of 2}}
double sin(double);
#pragma omp declare simd notinbranch simdlen(2)
double sin(double);

// CHECK: declare{{.*}} double @sin({{.*}}) #[[ATTR:[0-9]+]]
// CHECK: attributes #[[ATTR]] = {{.*}}"_ZGVnN2v_sin"
