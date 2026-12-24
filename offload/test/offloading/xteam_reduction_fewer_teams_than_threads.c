// RUN: %libomptarget-compile-run-and-check-generic
// RUN: %libomptarget-compileopt-run-and-check-generic

// REQUIRES: gpu
// FIXME: The last team hangs in the cross-team reduction.
// UNSUPPORTED: intelgpu

// More teams than a warp has lanes, but fewer than a team has threads. In the
// last team, only some threads then combine the values of the teams, but in
// more than one warp.

#include <stdio.h>

#define THREADS 256

static void reduce(int Teams) {
  int N = Teams * THREADS;
  long long Sum = 0;
  int Max = -1;

#pragma omp target teams distribute parallel for num_teams(Teams)              \
    thread_limit(THREADS) num_threads(THREADS) reduction(+ : Sum)              \
    reduction(max : Max)
  for (int I = 0; I < N; ++I) {
    Sum += I;
    if (I > Max)
      Max = I;
  }

  printf("%d teams: sum %s, max %s\n", Teams,
         Sum == (long long)N * (N - 1) / 2 ? "ok" : "wrong",
         Max == N - 1 ? "ok" : "wrong");
}

int main(void) {
  // CHECK: 100 teams: sum ok, max ok
  reduce(100);
  // CHECK: 128 teams: sum ok, max ok
  reduce(128);
  // CHECK: 255 teams: sum ok, max ok
  reduce(255);
  return 0;
}
