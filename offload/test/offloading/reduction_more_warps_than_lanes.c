// RUN: %libomptarget-compile-generic
// RUN: env IGC_ForceOCLSIMDWidth=16 %libomptarget-run-generic | %fcheck-generic
// RUN: %libomptarget-compileopt-generic
// RUN: env IGC_ForceOCLSIMDWidth=16 %libomptarget-run-generic | %fcheck-generic

// REQUIRES: gpu
// FIXME: The values of warps 16 and up are dropped, others counted repeatedly.
// XFAIL: intelgpu

// A team with more warps than a warp has lanes, so that the values of the warps
// do not fit in one warp. IGC_ForceOCLSIMDWidth sets the warp size on Intel
// GPUs: 272 to 1024 threads are 17 to 64 warps. Other GPUs ignore it.

#include <stdio.h>

static void reduce(int Threads) {
  int N = 8192, Max = -1;
  long long Sum = 0;

  // The values differ between threads: a sum of equal values can be right even
  // if some warps are dropped and others counted twice.
#pragma omp target teams distribute parallel for num_teams(1)                  \
    thread_limit(Threads) num_threads(Threads) reduction(+ : Sum)              \
    reduction(max : Max)
  for (int I = 0; I < N; ++I) {
    int V = I % Threads;
    Sum += V;
    if (V > Max)
      Max = V;
  }

  long long Expected = 0;
  for (int I = 0; I < N; ++I)
    Expected += I % Threads;
  printf("%d threads: sum %s, max %s\n", Threads,
         Sum == Expected ? "ok" : "wrong", Max == Threads - 1 ? "ok" : "wrong");
}

int main(void) {
  // CHECK: 256 threads: sum ok, max ok
  reduce(256);
  // CHECK: 272 threads: sum ok, max ok
  reduce(272);
  // CHECK: 500 threads: sum ok, max ok
  reduce(500);
  // CHECK: 1024 threads: sum ok, max ok
  reduce(1024);
  return 0;
}
