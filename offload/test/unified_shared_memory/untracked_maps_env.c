// RUN: %libomptarget-compile-generic
// RUN: env LIBOMPTARGET_USM_UNTRACKED_MAPS=0 %libomptarget-run-generic 2>&1 \
// RUN: | %fcheck-generic -check-prefix=TRACKED
// RUN: env LIBOMPTARGET_USM_UNTRACKED_MAPS=1 %libomptarget-run-generic 2>&1 \
// RUN: | %fcheck-generic -check-prefix=UNTRACKED
// REQUIRES: unified_shared_memory
// UNSUPPORTED: apu

// LIBOMPTARGET_USM_UNTRACKED_MAPS makes every map use the original storage
// without a mapping-table entry: `close` is ignored, and nothing is reported
// as present.

#include <omp.h>
#include <stdio.h>

#pragma omp requires unified_shared_memory

int X = 1;
int A[4];
struct S {
  int *P;
} S1 = {A};

int main() {
  int Dev = omp_get_default_device();

#pragma omp target data map(tofrom : X)
  {
    // TRACKED: present=1
    // UNTRACKED: present=0
    printf("present=%d\n", omp_target_is_present(&X, Dev));
  }

  // The device writes a separate copy only when close is honored.
#pragma omp target map(close, to : X)
  X = 2;
  // TRACKED: X=1
  // UNTRACKED: X=2
  printf("X=%d\n", X);

  // A close pointee makes an attachment that settles the storage of S1.
#pragma omp target map(tofrom : S1) map(close, tofrom : S1.P[0 : 4])
  S1.P[0] = 3;
  // TRACKED: A0=3 P_is_A=1
  // UNTRACKED: A0=3 P_is_A=1
  printf("A0=%d P_is_A=%d\n", A[0], S1.P == A);
  return 0;
}
