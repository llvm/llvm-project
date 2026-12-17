// RUN: %libomptarget-compileopt-run-and-check-generic
// FIXME: Add a %libomptarget-compile-run-and-check-generic RUN line. At -O0,
// the SPIR-V backend emits invalid calls for this test until #251222 lands.

// REQUIRES: gpu
// XFAIL: intelgpu

// Teams whose size is not a multiple of the warp size, so their last warp is
// partial.

#include <stdio.h>

#define N 100000

int main() {
  long long S40 = 0, S100 = 0;

#pragma omp target teams distribute parallel for num_teams(4) thread_limit(40) \
    reduction(+ : S40)
  for (int I = 1; I <= N; ++I)
    S40 += I;

#pragma omp target teams distribute parallel for num_teams(4)                  \
    thread_limit(100) reduction(+ : S100)
  for (int I = 1; I <= N; ++I)
    S100 += I;

  // CHECK: thread_limit(40): 5000050000
  printf("thread_limit(40): %lld\n", S40);
  // CHECK: thread_limit(100): 5000050000
  printf("thread_limit(100): %lld\n", S100);
  return 0;
}
