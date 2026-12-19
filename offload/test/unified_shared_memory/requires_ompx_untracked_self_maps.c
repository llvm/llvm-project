// RUN: %libomptarget-compile-generic -fopenmp-version=60
// RUN: %libomptarget-run-generic 2>&1 | %fcheck-generic
// REQUIRES: unified_shared_memory
// UNSUPPORTED: apu

// Under requires ompx_untracked_self_maps every mapping is a self map and gets
// no mapping-table entry: close is ignored, and nothing is reported as
// present. The same as LIBOMPTARGET_USM_UNTRACKED_MAPS=1, chosen by the
// program.

#include <omp.h>
#include <stdio.h>

#pragma omp requires ompx_untracked_self_maps

int X = 1;
int A[4];
struct S {
  int *P;
} S1 = {A};

int main() {
  int Dev = omp_get_default_device();

#pragma omp target data map(tofrom : X)
  {
    // CHECK: present=0
    printf("present=%d\n", omp_target_is_present(&X, Dev));
  }

#pragma omp target map(close, to : X)
  X = 2;
  // CHECK: X=2
  printf("X=%d\n", X);

#pragma omp target map(tofrom : S1) map(close, tofrom : S1.P[0 : 4])
  S1.P[0] = 3;
  // CHECK: A0=3 P_is_A=1
  printf("A0=%d P_is_A=%d\n", A[0], S1.P == A);
  return 0;
}
