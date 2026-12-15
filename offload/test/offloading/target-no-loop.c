// clang-format off
// C counterpart of fortran/target-no-loop.f90.

// RUN: %libomptarget-compile-generic -O3 -fopenmp-assume-threads-oversubscription -fopenmp-assume-teams-oversubscription
// RUN: env LIBOMPTARGET_INFO=16 OMP_NUM_TEAMS=16 OMP_TEAMS_THREAD_LIMIT=16 %libomptarget-run-generic 2>&1 | %fcheck-generic
// RUN: env LIBOMPTARGET_INFO=16 %libomptarget-run-generic 2>&1 | %fcheck-generic --check-prefix=DEFAULT
// REQUIRES: amdgpu

#include <omp.h>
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

static int global_iv;

int main(void) {
  int array[1024];
  static int big[1000000];
  int errors = 0;
  int red;

  for (int i = 0; i < 1024; ++i)
    array[i] = 1;

  // No-loop kernel
#pragma omp target teams distribute parallel for
  for (int i = 0; i < 1024; ++i)
    array[i] = i + 1;
  errors += check_errors(array);

  // Grid-stride loop kernel (num_teams clause blocks promotion to no-loop)
  for (int i = 0; i < 1024; ++i)
    array[i] = 1;
#pragma omp target teams distribute parallel for num_teams(3)
  for (int i = 0; i < 1024; ++i)
    array[i] = i + 1;
  errors += check_errors(array);

  // No-loop kernel
  for (int i = 0; i < 1024; ++i)
    array[i] = 1;
#pragma omp target teams distribute parallel for num_threads(64)
  for (int i = 0; i < 1024; ++i)
    array[i] = i + 1;
  errors += check_errors(array);

  // SPMD kernel
  for (int i = 0; i < 1024; ++i)
    array[i] = 1;
#pragma omp target parallel for
  for (int i = 0; i < 1024; ++i)
    array[i] = i + 1;
  errors += check_errors(array);

  // Generic kernel
  for (int i = 0; i < 1024; ++i)
    array[i] = 1;
#pragma omp target teams distribute
  for (int i = 0; i < 1024; ++i)
    array[i] = i + 1;
  errors += check_errors(array);

  // SPMD kernel (reduction clause blocks promotion to no-loop)
  for (int i = 0; i < 1024; ++i)
    array[i] = 1;
  red = 0;
#pragma omp target teams distribute parallel for reduction(+ : red)
  for (int i = 0; i < 1024; ++i)
    red += array[i];
  if (red != 1024)
    ++errors;

  // No-loop kernel with a lastprivate variable (final value from thread executing last iteration)
  for (int i = 0; i < 1024; ++i)
    array[i] = 1;

  int last = -1;
#pragma omp target teams distribute parallel for lastprivate(last) map(tofrom: last)
  for (int i = 0; i < 1024; ++i) {
    array[i] = i + 1;
    last = i;
  }
  errors += check_errors(array);
  if (last != 1023)
    ++errors;

  // No-loop kernel with a lastprivate loop counter (final value from evaluation at distribution level)
  for (int i = 0; i < 1024; ++i)
    array[i] = 1;
  int iv = -1;
#pragma omp target teams distribute parallel for lastprivate(iv) map(tofrom: iv)
  for (iv = 0; iv < 1024; ++iv)
    array[iv] = iv + 1;
  errors += check_errors(array);
  if (iv != 1024)
    ++errors;

  // No-loop simd kernel with a lastprivate loop counter
  for (int i = 0; i < 1024; ++i)
    array[i] = 1;
  int simd_iv = -1;
#pragma omp target teams distribute parallel for simd lastprivate(simd_iv) map(tofrom: simd_iv)
  for (simd_iv = 0; simd_iv < 1024; ++simd_iv)
    array[simd_iv] = simd_iv + 1;
  errors += check_errors(array);
  if (simd_iv != 1024)
    ++errors;

  // No-loop kernel
#pragma omp target teams distribute parallel for
  for (int i = 0; i < 1000000; ++i)
    big[i] = i + 1;
  for (int i = 0; i < 1000000; ++i)
    if (big[i] != i + 1)
      ++errors;

  // No-loop kernel, loop counter declared at file scope
  reset(array);
#pragma omp target teams distribute parallel for
  for (global_iv = 0; global_iv < 1024; ++global_iv)
    array[global_iv] = global_iv + 1;
  errors += check_errors(array);

  // No-loop kernel with a step of two
  for (int i = 0; i < 1024; ++i)
    array[i] = i % 2 ? i + 1 : 1;
#pragma omp target teams distribute parallel for
  for (int i = 0; i < 1024; i += 2)
    array[i] = i + 1;
  errors += check_errors(array);

  // No-loop kernel skipping iterations with continue
  for (int i = 0; i < 1024; ++i)
    array[i] = i < 10 ? i + 1 : 1;
#pragma omp target teams distribute parallel for
  for (int i = 0; i < 1024; ++i) {
    if (i < 10)
      continue;
    array[i] = i + 1;
  }
  errors += check_errors(array);

  // No-loop kernel with an inner parallel region
  reset(array);
#pragma omp target teams distribute parallel for
  for (int i = 0; i < 1024; ++i) {
#pragma omp parallel
    if (omp_get_thread_num() == 0)
      array[i] = i + 1;
  }
  errors += check_errors(array);

  // SPMD kernel (a chunk size other than one blocks promotion to no-loop)
  reset(array);
#pragma omp target teams distribute parallel for schedule(static, 10)
  for (int i = 0; i < 1024; ++i)
    array[i] = i + 1;
  errors += check_errors(array);

  // No-loop kernels, split spellings
  reset(array);
#pragma omp target teams
#pragma omp distribute parallel for
  for (int i = 0; i < 1024; ++i)
    array[i] = i + 1;
  errors += check_errors(array);

  reset(array);
#pragma omp target
#pragma omp teams
#pragma omp distribute parallel for
  for (int i = 0; i < 1024; ++i)
    array[i] = i + 1;
  errors += check_errors(array);

  reset(array);
#pragma omp target
#pragma omp teams distribute parallel for
  for (int i = 0; i < 1024; ++i)
    array[i] = i + 1;
  errors += check_errors(array);

  printf("number of errors: %d\n", errors);
  return 0;
}

// CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
// CHECK:  info: #Args: 2 Teams x Thrds:   64x  16
// CHECK:  omptarget device {{[0-9]+}} info: Launching kernel
// CHECK-NOT: No-Loop
// CHECK:  info: #Args: 2 Teams x Thrds:   3x  16 {{.*}}
// CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
// CHECK:  info: #Args: 2 Teams x Thrds:   64x  16 {{.*}}
// CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD mode
// CHECK:  info: #Args: 2 Teams x Thrds:   1x  16
// CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} Generic-SPMD mode
// CHECK:  info: #Args: 2 Teams x Thrds:   16x  16 {{.*}}
// CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD mode
// CHECK:  info: #Args: 3 Teams x Thrds:   16x  16 {{.*}}
// CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
// CHECK:  info: #Args: 3 Teams x Thrds:   64x  16 {{.*}}
// CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
// CHECK:  info: #Args: 3 Teams x Thrds:   64x  16 {{.*}}
// CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
// CHECK:  info: #Args: 3 Teams x Thrds:   64x  16 {{.*}}
// CHECK:  omptarget device {{[0-9]+}} info: Launching kernel
// CHECK-SAME: with {{\[}}[[#TEAMS:]],1,1] blocks
// CHECK-SAME: and {{\[}}[[#THRDS:]],1,1] threads in SPMD-No-Loop mode
// CHECK-SAME: with tripcount [[#min(mul(TEAMS,THRDS),1000000)]]
// CHECK: Launching kernel {{.*}} with [64,1,1] blocks
// CHECK-SAME: and [16,1,1] threads in SPMD-No-Loop mode
// CHECK: Launching kernel {{.*}} with [32,1,1] blocks
// CHECK-SAME: and [16,1,1] threads in SPMD-No-Loop mode
// CHECK-SAME: with tripcount 512
// CHECK-COUNT-2: [64,1,1] blocks and [16,1,1] threads in SPMD-No-Loop mode
// CHECK:  omptarget device {{[0-9]+}} info: Launching kernel
// CHECK-NOT: No-Loop
// CHECK-COUNT-3: [64,1,1] blocks and [16,1,1] threads in SPMD-No-Loop mode
// CHECK:  number of errors: 0

// DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
// DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel
// DEFAULT-NOT: No-Loop
// DEFAULT:  info: #Args: 2 Teams x Thrds:    3x{{ *[0-9]+}}
// DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
// DEFAULT:  info: #Args: 2 Teams x Thrds: {{ *[0-9]+}}x  64
// DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD mode
// DEFAULT:  info: #Args: 2 Teams x Thrds:    1x{{ *[0-9]+}}
// DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} Generic-SPMD mode
// DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD mode
// DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel
// DEFAULT-SAME: with {{\[}}[[#TEAMS:]],1,1] blocks
// DEFAULT-SAME: and {{\[}}[[#THRDS:]],1,1] threads in SPMD-No-Loop mode
// DEFAULT-SAME: with tripcount [[#min(mul(TEAMS,THRDS),1000000)]]
// DEFAULT:  number of errors: 0
