// RUN: %libomptarget-compile-generic -fopenmp-version=60
// RUN: %libomptarget-run-generic 2>&1 | %fcheck-generic

// REQUIRES: omp_taskgraph_experimental
// REQUIRES: amdgpu

// A graph that copies a range the program has pinned the middle of.  This
// device only copies host memory as a queued copy runs if the memory is
// registered with it, so a replay registers the ranges its copies touch, and a
// range that takes in someone else's registration without lying inside it
// cannot be registered.  Such a replay is turned away before anything is
// issued and libomp runs the graph's target constructs itself: the message
// shows that this is the path taken, and the answer has to be right all the
// same.

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

void *llvm_omp_target_lock_mem(void *Ptr, size_t Size, int DeviceNum);
void llvm_omp_target_unlock_mem(void *Ptr, int DeviceNum);

#define N (1 << 20)
#define LO (N / 4)
#define LEN (N / 2)
#define ITERS 4

int main(void) {
  int Device = omp_get_default_device();
  int *A = (int *)aligned_alloc(4096, N * sizeof(int));
  int Errors = 0;
  for (int I = 0; I < N; ++I)
    A[I] = 0;

  // Inside the range the graph maps, and smaller than it.
  int *Pinned = A + 3 * (N / 8);
  if (!llvm_omp_target_lock_mem(Pinned, (N / 8) * sizeof(int), Device)) {
    printf("could not pin\n");
    return 1;
  }

  for (int It = 0; It < ITERS; ++It) {
    for (int I = LO; I < LO + LEN; ++I)
      A[I] = 100 * (It + 1) + I;

#pragma omp taskgraph
    {
#pragma omp target map(tofrom : A[LO : LEN])
      for (int I = LO; I < LO + LEN; ++I)
        A[I] *= 2;

#pragma omp target map(tofrom : A[LO : LEN])
      for (int I = LO; I < LO + LEN; ++I)
        A[I] += 1;
    }

    for (int I = LO; I < LO + LEN; ++I)
      if (A[I] != 2 * (100 * (It + 1) + I) + 1)
        ++Errors;
  }

  llvm_omp_target_unlock_mem(Pinned, Device);

  // CHECK: replays on the host this time
  // CHECK: errors: 0
  printf("errors: %d\n", Errors);

  free(A);
  return Errors != 0;
}
