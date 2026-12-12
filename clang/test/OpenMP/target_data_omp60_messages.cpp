// RUN: %clang_cc1 -verify=omp60 -fopenmp -fopenmp-version=60 \
// RUN:   -fopenmp-target-data-task -fsyntax-only %s
// RUN: %clang_cc1 -verify=omp52 -fopenmp -fopenmp-version=52 \
// RUN:   -fsyntax-only %s

// From OpenMP 6.0, 'target data' takes the task clauses of its constituent
// task: affinity, allocate, depend, detach, firstprivate, in_reduction,
// mergeable, nogroup, priority, private and shared. Below 6.0 each of them is
// an unexpected clause.

// omp60-no-diagnostics

typedef unsigned long omp_event_handle_t;
typedef enum omp_allocator_handle_t {
  omp_null_allocator = 0,
  omp_default_mem_alloc = 1,
  omp_large_cap_mem_alloc = 2,
  omp_const_mem_alloc = 3,
  omp_high_bw_mem_alloc = 4,
  omp_low_lat_mem_alloc = 5,
  omp_cgroup_mem_alloc = 6,
  omp_pteam_mem_alloc = 7,
  omp_thread_mem_alloc = 8,
  KMP_ALLOCATOR_MAX_HANDLE = __UINTPTR_MAX__
} omp_allocator_handle_t;

void foo(int);

void test(int *a, int x, int y, omp_event_handle_t evt) {
  // omp52-error@+1 {{unexpected OpenMP clause 'affinity' in directive '#pragma omp target data'}}
#pragma omp target data map(tofrom : a[0:10]) affinity(a[0:10])
  foo(0);
  // omp52-error@+1 {{unexpected OpenMP clause 'allocate' in directive '#pragma omp target data'}}
#pragma omp target data map(tofrom : a[0:10]) private(x) allocate(omp_default_mem_alloc : x)
  // omp52-error@-1 {{unexpected OpenMP clause 'private' in directive '#pragma omp target data'}}
  foo(0);
  // omp52-error@+1 {{unexpected OpenMP clause 'depend' in directive '#pragma omp target data'}}
#pragma omp target data map(tofrom : a[0:10]) depend(in : y)
  foo(0);
  // omp52-error@+1 {{unexpected OpenMP clause 'detach' in directive '#pragma omp target data'}}
#pragma omp target data map(tofrom : a[0:10]) detach(evt)
  foo(0);
  // omp52-error@+1 {{unexpected OpenMP clause 'firstprivate' in directive '#pragma omp target data'}}
#pragma omp target data map(tofrom : a[0:10]) firstprivate(x)
  foo(x);
#pragma omp taskgroup task_reduction(+ : x)
  // omp52-error@+1 {{unexpected OpenMP clause 'in_reduction' in directive '#pragma omp target data'}}
#pragma omp target data map(tofrom : a[0:10]) in_reduction(+ : x)
  foo(x);
  // omp52-error@+1 {{unexpected OpenMP clause 'mergeable' in directive '#pragma omp target data'}}
#pragma omp target data map(tofrom : a[0:10]) mergeable
  foo(0);
  // omp52-error@+1 {{unexpected OpenMP clause 'nogroup' in directive '#pragma omp target data'}}
#pragma omp target data map(tofrom : a[0:10]) nogroup
  foo(0);
  // omp52-error@+1 {{unexpected OpenMP clause 'priority' in directive '#pragma omp target data'}}
#pragma omp target data map(tofrom : a[0:10]) priority(2)
  foo(0);
  // omp52-error@+1 {{unexpected OpenMP clause 'shared' in directive '#pragma omp target data'}}
#pragma omp target data map(tofrom : a[0:10]) shared(x)
  foo(x);
}
