// RUN: %libomptarget-compile-run-and-check-generic
// RUN: %libomptarget-compileopt-run-and-check-generic

// REQUIRES: intelgpu

// Without GPU libc, printf is the OpenCL printf, which returns 0 on success.

#include <stdio.h>

int main(void) {
  int rc = -1;
#pragma omp target map(from : rc)
  rc = printf("device %d\n", 7);

  // CHECK-DAG: device 7
  // CHECK-DAG: rc = 0
  printf("rc = %d\n", rc);
  return 0;
}
