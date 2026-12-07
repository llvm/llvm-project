// RUN: %libomptarget-compile-generic
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY %libomptarget-run-generic | %fcheck-generic
// RUN: %libomptarget-compile-generic -fopenmp-enable-irbuilder
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY %libomptarget-run-generic | %fcheck-generic
// RUN: %libomptarget-compile-generic -O3
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY %libomptarget-run-generic | %fcheck-generic
// RUN: %libomptarget-compile-generic -O3 -fopenmp-enable-irbuilder
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY %libomptarget-run-generic | %fcheck-generic
// REQUIRES: gpu

#include <stdio.h>

#define N 4099

int main(void) {
  int visits[N];
  const int sizes[] = {0, 1, 17, N};

  for (int s = 0; s < 4; ++s) {
    int n = sizes[s];
    for (int i = 0; i < N; ++i)
      visits[i] = 0;

    // The largest case requires multiple iterations per thread. Atomic
    // increments detect duplicate work as well as missed iterations.
#pragma omp target teams distribute parallel for map(tofrom : visits)          \
    num_teams(2) thread_limit(32)
    for (int i = 0; i < n; ++i)
#pragma omp atomic update
      visits[i] += 1;

    for (int i = 0; i < N; ++i)
      if (visits[i] != (i < n))
        return 1;

    // Exercise a descending loop with a 64-bit induction variable.
#pragma omp target teams distribute parallel for map(tofrom : visits)          \
    num_teams(2) thread_limit(32)
    for (long long i = (long long)n - 1; i >= 0; --i)
#pragma omp atomic update
      visits[i] += 1;

    for (int i = 0; i < N; ++i)
      if (visits[i] != 2 * (i < n))
        return 1;
  }

  // The flattened iteration space is also larger than the launch grid.
  for (int i = 0; i < N; ++i)
    visits[i] = 0;
#pragma omp target teams distribute parallel for collapse(2)                   \
    map(tofrom : visits) num_teams(2) thread_limit(32)
  for (int i = 0; i < 31; ++i)
    for (int j = 0; j < 37; ++j)
#pragma omp atomic update
      visits[i * 37 + j] += 1;

  for (int i = 0; i < N; ++i)
    if (visits[i] != (i < 31 * 37))
      return 1;

  // CHECK: PASS
  puts("PASS");
  return 0;
}
