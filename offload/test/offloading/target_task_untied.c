// RUN: %libomptarget-compile-run-and-check-generic
// RUN: %libomptarget-compileopt-run-and-check-generic

// Check untied tasks in a target region. An untied task re-enqueues itself at
// each task scheduling point, and the device runtime has to resume it there
// rather than run it as a nested task.

#include <stdio.h>

int main(void) {
  int res[4] = {0};

#pragma omp target map(tofrom : res)
  {
    // An untied task with local variables, which are kept in the task.
#pragma omp task untied shared(res)
    {
      int local = 42;
      long local_arr[2] = {3, 4};
      res[0] = local + local_arr[1];
    }

    // An untied task that reaches a task scheduling point many times.
#pragma omp task untied shared(res)
    {
      int sum = 0;
      for (int i = 0; i < 1000; ++i) {
        sum += i;
#pragma omp taskyield
      }
      res[1] = sum;
    }

    // An untied task that creates a task and waits for it.
#pragma omp task untied shared(res)
    {
      int child = 0;
#pragma omp task shared(child)
      child = 5;
#pragma omp taskwait
      res[2] = child + 1;
    }

    // An undeferred untied task.
#pragma omp task untied if (0) shared(res)
    {
      int local = 7;
#pragma omp taskyield
      res[3] = local * 2;
    }
#pragma omp taskwait
  }

  // CHECK: locals: 46
  printf("locals: %d\n", res[0]);
  // CHECK: taskyield: 499500
  printf("taskyield: %d\n", res[1]);
  // CHECK: taskwait: 6
  printf("taskwait: %d\n", res[2]);
  // CHECK: if0: 14
  printf("if0: %d\n", res[3]);
  return 0;
}
