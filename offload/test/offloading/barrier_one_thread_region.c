// RUN: %libomptarget-compile-run-and-check-generic
// RUN: %libomptarget-compileopt-run-and-check-generic
// FIXME: The barrier waits for threads that are not in the parallel region.
// UNSUPPORTED: gpu

// The parallel region has one thread, but its value of num_threads is only
// known on the device, so the team is launched with more threads. The other
// threads do not reach the barrier.

#include <omp.h>
#include <stdio.h>

int main(void) {
  int Before = 0, After = 0, NumThreads = 0;
#pragma omp target teams num_teams(1) thread_limit(128)                        \
    map(tofrom : Before, After, NumThreads)
#pragma omp parallel num_threads(omp_is_initial_device() ? 128 : 1)
  {
    NumThreads = omp_get_num_threads();
#pragma omp atomic
    ++Before;
#pragma omp barrier
#pragma omp atomic
    ++After;
  }

  // CHECK: threads 1, before 1, after 1
  printf("threads %d, before %d, after %d\n", NumThreads, Before, After);
  return 0;
}
