// RUN: %libomp-compile-and-run

// GCC compiles an unnamed critical section to calls to GOMP_critical_start
// and GOMP_critical_end. Call them directly, since Clang does not use them.

#include "omp_testsuite.h"

#if !defined(_WIN32)
void GOMP_critical_start(void);
void GOMP_critical_end(void);

int test_gomp_critical() {
  volatile int inside = 0;
  int sum = 0;
  int nthreads = 0;
  int failed = 0;

#pragma omp parallel
  {
    int i;
#pragma omp single
    nthreads = omp_get_num_threads();

    for (i = 0; i < 1000; i++) {
      GOMP_critical_start();
      if (inside++)
        failed = 1;
      sum++;
      inside--;
      GOMP_critical_end();
    }
  }
  return !failed && sum == 1000 * nthreads;
}
#endif

int main() {
#if defined(_WIN32)
  // The GOMP entry points are not built on Windows.
  printf("GOMP_critical_start not available, skipping test...\n");
  return 0;
#else
  int i;
  int num_failed = 0;

  for (i = 0; i < REPETITIONS; i++) {
    if (!test_gomp_critical())
      num_failed++;
  }
  return num_failed;
#endif
}
