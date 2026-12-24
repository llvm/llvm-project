// RUN: %libomptarget-compile-generic -fopenmp-version=60
// RUN: %libomptarget-run-generic 2>&1 | %fcheck-generic
// RUN: %not --crash %libomptarget-run-generic associated 2>&1 \
// RUN: | %fcheck-generic -check-prefix=ASSOC
// REQUIRES: unified_shared_memory
// UNSUPPORTED: apu

// Under requires self_maps every mapping is a self map: close is ignored, so
// nothing gets storage of its own, while mappings are still tracked.

#include <omp.h>
#include <stdio.h>
#include <string.h>

#pragma omp requires self_maps

int X = 1;
int A[4];
struct S {
  int *P;
} S1 = {A};

int main(int argc, char **argv) {
  int Dev = omp_get_default_device();

  if (argc > 1 && !strcmp(argv[1], "associated")) {
    // A pointee with separate device storage cannot be attached to a pointer
    // whose storage is the original one.
    void *DA = omp_target_alloc(sizeof(A), Dev);
    if (!DA || omp_target_associate_ptr(A, DA, sizeof(A), 0, Dev))
      return 1;
    // ASSOC: cannot be attached
#pragma omp target map(tofrom : S1) map(tofrom : S1.P[0 : 4])
    S1.P[0] = 5;
    return 0;
  }

  // Mappings are tracked.
#pragma omp target data map(tofrom : X)
  {
    // CHECK: present=1 mapped=original
    printf("present=%d mapped=%s\n", omp_target_is_present(&X, Dev),
           omp_get_mapped_ptr(&X, Dev) == &X ? "original" : "separate");
  }

  // close is ignored: the device writes the original X.
#pragma omp target map(close, to : X)
  X = 2;
  // CHECK: X=2
  printf("X=%d\n", X);

  // A close pointee mapped by an enclosing region stays on the original
  // storage, so the structure holding the pointer does not need storage of its
  // own either.
#pragma omp target data map(close, tofrom : A)
#pragma omp target data map(tofrom : S1) map(tofrom : S1.P[0 : 4])
  {
#pragma omp target
    S1.P[0] = 3;
    // CHECK: A=original S1=original
    printf("A=%s S1=%s\n",
           omp_get_mapped_ptr(A, Dev) == A ? "original" : "separate",
           omp_get_mapped_ptr(&S1, Dev) == &S1 ? "original" : "separate");
  }
  // CHECK: A0=3 P_is_A=1
  printf("A0=%d P_is_A=%d\n", A[0], S1.P == A);
  return 0;
}
