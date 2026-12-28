// RUN: %libomptarget-compile-run-and-check-generic
// RUN: %libomptarget-compileopt-run-and-check-generic
// FIXME: Needs malloc for the thread states, which Intel GPUs lack. The similar
// bug64959.c is flaky on the other GPUs.
// UNSUPPORTED: gpu

// The nested regions have one thread each. The threads of the outer region
// execute a different number of them, so their barriers must not wait for the
// other threads of the team.

#include <stdio.h>

#pragma omp declare target
static int work(int N) {
  int Sum = 0;
#pragma omp parallel
  {
#pragma omp for reduction(+ : Sum)
    for (int I = 0; I < N; ++I)
      Sum += I;
#pragma omp barrier
#pragma omp for
    for (int I = 0; I < N; ++I)
      Sum += 1;
  }
  return Sum;
}
#pragma omp end declare target

int main(void) {
  int Result[200] = {0}, Errors = 0;
#pragma omp target teams distribute parallel for num_teams(1)                  \
    thread_limit(128) map(tofrom : Result)
  for (int I = 0; I < 200; ++I)
    Result[I] = work(4);

  for (int I = 0; I < 200; ++I)
    Errors += Result[I] != 10;

  // CHECK: errors: 0
  printf("errors: %d\n", Errors);
  return 0;
}
