// RUN: %libomptarget-compile-run-and-check-generic
// RUN: %libomptarget-compileopt-run-and-check-generic

// FIXME: An untied task in a target region faults at run time on NVPTX.
// UNSUPPORTED: nvidiagpu
// UNSUPPORTED: intelgpu

// Check the local variables of an untied task in a target region.

#include <stdio.h>

int main(void) {
  int res = 0;

#pragma omp target map(tofrom : res)
  {
#pragma omp task untied shared(res)
    {
      int local = 42;
      long local_arr[2] = {3, 4};
      res = local + local_arr[1];
    }
#pragma omp taskwait
  }

  // CHECK: untied: 46
  printf("untied: %d\n", res);
  return 0;
}
