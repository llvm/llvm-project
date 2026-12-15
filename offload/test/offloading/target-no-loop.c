// clang-format off
// C counterpart of fortran/target-no-loop.f90.

// RUN: %libomptarget-compile-generic -O3 -fopenmp-assume-threads-oversubscription -fopenmp-assume-teams-oversubscription
// RUN: env LIBOMPTARGET_INFO=16 OMP_NUM_TEAMS=16 OMP_TEAMS_THREAD_LIMIT=16 %libomptarget-run-generic 2>&1 | %fcheck-generic
// RUN: env LIBOMPTARGET_INFO=16 %libomptarget-run-generic 2>&1 | %fcheck-generic --check-prefix=DEFAULT
// RUN: %libomptarget-compile-generic -O3 -fopenmp-target-fast -DNO_NESTED_PARALLELISM
// RUN: env LIBOMPTARGET_INFO=16 %libomptarget-run-generic 2>&1 | %fcheck-generic --check-prefix=FAST
// RUN: %libomptarget-compile-generic -O2 -fopenmp-assume-threads-oversubscription -fopenmp-assume-teams-oversubscription -fopenmp-assume-no-nested-parallelism -fopenmp-assume-no-thread-state -DNO_NESTED_PARALLELISM
// RUN: env LIBOMPTARGET_INFO=16 %libomptarget-run-generic 2>&1 | %fcheck-generic --check-prefix=FAST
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

#pragma omp declare target
static int add_one(int i) { return i + 1; }
#pragma omp end declare target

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

#ifndef NO_NESTED_PARALLELISM
  // No-loop kernel with an inner parallel region
  reset(array);
#pragma omp target teams distribute parallel for
  for (int i = 0; i < 1024; ++i) {
#pragma omp parallel
    if (omp_get_thread_num() == 0)
      array[i] = i + 1;
  }
  errors += check_errors(array);
#endif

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

  int n = 1024;
  int rt_array[n];

  // No-loop kernel, loop counter declared before the loop
  reset(rt_array);
  int j;
#pragma omp target teams distribute parallel for
  for (j = 0; j < 1024; ++j)
    rt_array[j] = j + 1;
  errors += check_errors(rt_array);

  // No-loop kernel calling a declare target function
  reset(rt_array);
#pragma omp target teams distribute parallel for
  for (int i = 0; i < 1024; ++i)
    rt_array[i] = add_one(i);
  errors += check_errors(rt_array);

  // No-loop kernel calling an OpenMP runtime function
  reset(rt_array);
#pragma omp target teams distribute parallel for
  for (int i = 0; i < 1024; ++i)
    if (omp_get_num_teams() > 0)
      rt_array[i] = i + 1;
  errors += check_errors(rt_array);

  // No-loop kernel with an inner simd loop
  int inner[n][4];
#pragma omp target teams distribute parallel for map(from : inner)
  for (int i = 0; i < 1024; ++i)
#pragma omp simd
    for (int k = 0; k < 4; ++k)
      inner[i][k] = i * 4 + k;
  for (int i = 0; i < 1024; ++i)
    for (int k = 0; k < 4; ++k)
      if (inner[i][k] != i * 4 + k)
        ++errors;

  // No-loop kernel with a thread_limit clause
  reset(rt_array);
#pragma omp target teams distribute parallel for thread_limit(128)
  for (int i = 0; i < 1024; ++i)
    rt_array[i] = i + 1;
  errors += check_errors(rt_array);

  // No-loop kernel with a thread_limit clause above the default block size
  reset(rt_array);
#pragma omp target teams distribute parallel for thread_limit(512)
  for (int i = 0; i < 1024; ++i)
    rt_array[i] = i + 1;
  errors += check_errors(rt_array);

  // No-loop kernel with a num_threads clause at the default block size
  reset(rt_array);
#pragma omp target teams distribute parallel for num_threads(256)
  for (int i = 0; i < 1024; ++i)
    rt_array[i] = i + 1;
  errors += check_errors(rt_array);

  // No-loop kernel with a num_threads clause above the default block size
  reset(rt_array);
#pragma omp target teams distribute parallel for num_threads(512)
  for (int i = 0; i < 1024; ++i)
    rt_array[i] = i + 1;
  errors += check_errors(rt_array);

  // No-loop kernel with a loop length known only at run time
  reset(array);
#pragma omp target teams distribute parallel for
  for (int i = 0; i < n; ++i)
    array[i] = i + 1;
  errors += check_errors(array);

  // No-loop kernel on an array sized at run time
  {
    int vla[n];
    for (int i = 0; i < n; ++i)
      vla[i] = 1;
#pragma omp target teams distribute parallel for
    for (int i = 0; i < n; ++i)
      vla[i] = i + 1;
    errors += check_errors(vla);
  }

  // No-loop kernel on an array reached through a pointer, mapped as a slice
  reset(array);
  int *p = array;
#pragma omp target teams distribute parallel for map(tofrom : p[0 : n])
  for (int i = 0; i < n; ++i)
    p[i] = i + 1;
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
// CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
// CHECK-NEXT:  info: #Args: 3 Teams x Thrds:   64x  16 {{.*}}
// CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
// CHECK-NEXT:  info: #Args: 3 Teams x Thrds:   64x  16 {{.*}}
// CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
// CHECK-NEXT:  info: #Args: 3 Teams x Thrds:   64x  16 {{.*}}
// CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
// CHECK-NEXT:  info: #Args: 3 Teams x Thrds:   64x  16 {{.*}}
// CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
// CHECK-NEXT:  info: #Args: 3 Teams x Thrds:   64x  16 {{.*}}
// CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
// CHECK-NEXT:  info: #Args: 3 Teams x Thrds:   64x  16 {{.*}}
// CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
// CHECK-NEXT:  info: #Args: 3 Teams x Thrds:   64x  16 {{.*}}
// CHECK:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
// CHECK-NEXT:  info: #Args: 3 Teams x Thrds:   64x  16 {{.*}}
// CHECK-COUNT-3: [64,1,1] blocks and [16,1,1] threads in SPMD-No-Loop mode
// CHECK:  number of errors: 0

// DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
// DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel
// DEFAULT-NOT: No-Loop
// DEFAULT:  info: #Args: 2 Teams x Thrds:    3x{{ *[0-9]+}}
// DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
// DEFAULT:  info: #Args: 2 Teams x Thrds: {{ *[0-9]+}}x  64 (MaxFlatWorkGroupSize: 64)
// DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD mode
// DEFAULT:  info: #Args: 2 Teams x Thrds:    1x{{ *[0-9]+}}
// DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} Generic-SPMD mode
// DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD mode
// DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel
// DEFAULT-SAME: with {{\[}}[[#TEAMS:]],1,1] blocks
// DEFAULT-SAME: and {{\[}}[[#THRDS:]],1,1] threads in SPMD-No-Loop mode
// DEFAULT-SAME: with tripcount [[#min(mul(TEAMS,THRDS),1000000)]]
// DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} and [128,1,1] threads in SPMD-No-Loop mode
// DEFAULT:  info: #Args: 3 Teams x Thrds: {{ *[0-9]+}}x 128 (MaxFlatWorkGroupSize: 128)
// DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} and [512,1,1] threads in SPMD-No-Loop mode
// DEFAULT:  info: #Args: 3 Teams x Thrds: {{ *[0-9]+}}x 512 (MaxFlatWorkGroupSize: 512)
// DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} and [256,1,1] threads in SPMD-No-Loop mode
// DEFAULT:  info: #Args: 3 Teams x Thrds: {{ *[0-9]+}}x 256 (MaxFlatWorkGroupSize: 256)
// DEFAULT:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} and [512,1,1] threads in SPMD-No-Loop mode
// DEFAULT:  info: #Args: 3 Teams x Thrds: {{ *[0-9]+}}x 512 (MaxFlatWorkGroupSize: 512)
// DEFAULT:  number of errors: 0

// FAST:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
// FAST:  omptarget device {{[0-9]+}} info: Launching kernel
// FAST-NOT: No-Loop
// FAST:  omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
// FAST:  omptarget device {{[0-9]+}} info: Launching kernel
// FAST-NOT: No-Loop
// FAST:  omptarget device {{[0-9]+}} info: Launching kernel
// FAST-NOT: No-Loop
// FAST:  omptarget device {{[0-9]+}} info: Launching kernel
// FAST-NOT: No-Loop
// FAST-COUNT-7: omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
// FAST:  omptarget device {{[0-9]+}} info: Launching kernel
// FAST-NOT: No-Loop
// FAST-COUNT-14: omptarget device {{[0-9]+}} info: Launching kernel {{.*}} SPMD-No-Loop mode
// FAST:  number of errors: 0
