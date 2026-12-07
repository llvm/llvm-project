// RUN: %libomptarget-compile-generic -fopenmp-version=60
// RUN: %libomptarget-run-generic 2>&1 | \
// RUN:   %fcheck-generic --implicit-check-not='replays on the host'
// RUN: env LIBOMPTARGET_LOCK_MAPPED_HOST_BUFFERS=on \
// RUN:   %libomptarget-run-generic 2>&1 | \
// RUN:   %fcheck-generic --implicit-check-not='replays on the host'

// REQUIRES: omp_taskgraph_experimental

// A graph whose copies touch part of a range that is mapped, and with the
// second RUN line registered with the device, from outside the graph.  A
// replay on the device's queues may have to register the host memory its
// copies touch, and here that memory lies inside memory the device already
// holds a registration for.  That is one more use of the same registration, so
// no replay is turned away to the host for it, which is what the absence of
// the message checks.
//
// `always` is what makes the graph copy at all: the enclosing region owns the
// range's implicit transfers.

#include <stdio.h>
#include <stdlib.h>

#define N (1 << 18)
#define LO (N / 4)
#define LEN (N / 2)
#define ITERS 4

int main(void) {
  int *A = (int *)malloc(N * sizeof(int));
  int Errors = 0;
  for (int I = 0; I < N; ++I)
    A[I] = 0;

#pragma omp target data map(alloc : A[0 : N])
  {
    for (int It = 0; It < ITERS; ++It) {
      for (int I = LO; I < LO + LEN; ++I)
        A[I] = 100 * (It + 1) + I;

#pragma omp taskgraph
      {
#pragma omp target map(always, tofrom : A[LO : LEN])
        for (int I = LO; I < LO + LEN; ++I)
          A[I] *= 2;

#pragma omp target map(always, tofrom : A[LO : LEN])
        for (int I = LO; I < LO + LEN; ++I)
          A[I] += 1;
      }

      for (int I = LO; I < LO + LEN; ++I)
        if (A[I] != 2 * (100 * (It + 1) + I) + 1)
          ++Errors;
    }
  }

  // CHECK: errors: 0
  printf("errors: %d\n", Errors);

  free(A);
  return Errors != 0;
}
