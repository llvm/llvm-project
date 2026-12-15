// clang-format off
// RUN: %libomptarget-compile-generic -O3
// RUN: env LIBOMPTARGET_INFO=16 OMP_NUM_TEAMS=16 OMP_TEAMS_THREAD_LIMIT=16 \
// RUN:   %libomptarget-run-generic 2>&1 | %fcheck-generic
// RUN: env LIBOMPTARGET_INFO=16 %libomptarget-run-generic 2>&1 \
// RUN:   | %fcheck-generic --check-prefix=DEFAULT
// REQUIRES: amdgpu

#include <stdio.h>

static int check_errors(int *array) {
  int errors = 0;
  for (int i = 0; i < 1024; ++i)
    if (array[i] != i + 1)
      ++errors;
  return errors;
}

static void reset(int *array) {
  for (int i = 0; i < 1024; ++i)
    array[i] = 1;
}

int main(void) {
  int array[1024];
  int errors = 0;

  // Grid-stride loop kernel with a lastprivate variable
  for (int i = 0; i < 1024; ++i)
    array[i] = 1;
  int grid_stride_last = -1;
#pragma omp target teams distribute parallel for num_teams(3)                  \
    lastprivate(grid_stride_last) map(tofrom : grid_stride_last)
  for (int i = 0; i < 1024; ++i) {
    array[i] = i + 1;
    grid_stride_last = i;
  }
  errors += check_errors(array);
  if (grid_stride_last != 1023)
    ++errors;

  // Grid-stride loop kernel, team count capped by OMP_NUM_TEAMS
  reset(array);
#pragma omp target teams distribute parallel for
  for (int i = 0; i < 1024; ++i)
    array[i] = i + 1;
  errors += check_errors(array);

  // Grid-stride loop kernel, num_teams clause on a nested teams directive
  reset(array);
#pragma omp target
#pragma omp teams num_teams(20)
#pragma omp distribute parallel for
  for (int i = 0; i < 1024; ++i)
    array[i] = i + 1;
  errors += check_errors(array);

  printf("number of errors: %d\n", errors);
  return 0;
}

// CHECK:  omptarget device {{[0-9]+}} info: Launching kernel
// CHECK-SAME: {{.*}} SPMD-Grid-Stride-Loop mode
// CHECK:  info: #Args: 3 Teams x Thrds:    3x  16 {{.*}}
// CHECK: Launching kernel {{.*}} with [16,1,1] blocks
// CHECK-SAME: and [16,1,1] threads in SPMD-Grid-Stride-Loop mode
// CHECK: Launching kernel {{.*}} with [16,1,1] blocks
// CHECK-SAME: and [16,1,1] threads in SPMD-Grid-Stride-Loop mode
// CHECK:  number of errors: 0

// DEFAULT: Launching kernel {{.*}} with [3,1,1] blocks
// DEFAULT-SAME: threads in SPMD-Grid-Stride-Loop mode
// DEFAULT: Launching kernel {{.*}} SPMD-Grid-Stride-Loop mode
// DEFAULT: Launching kernel {{.*}} with [20,1,1] blocks
// DEFAULT-SAME: threads in SPMD-Grid-Stride-Loop mode
// DEFAULT:  number of errors: 0
