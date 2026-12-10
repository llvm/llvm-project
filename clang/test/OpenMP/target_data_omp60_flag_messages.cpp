// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=60 -fsyntax-only %s
// RUN: %clang_cc1 -verify=task -fopenmp -fopenmp-version=60 \
// RUN:   -fopenmp-target-data-task -fsyntax-only %s

// From OpenMP 6.0 'target data' takes 'nowait' and the clauses of its
// constituent task, B. Codegen does not create B yet, so the parser accepts
// them only with -fopenmp-target-data-task. Without it, the parser rejects
// each of them as unexpected, as it did before OpenMP 6.0 support, instead of
// ignoring it. The clauses that 'target data' had before are still accepted.

// task-no-diagnostics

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

int get_index(void);
void foo(int);

void test(int *a, int x, int y, omp_event_handle_t evt) {
  // expected-error@+1 {{unexpected OpenMP clause 'affinity' in directive '#pragma omp target_data'}}
#pragma omp target data map(tofrom : a[0:10]) affinity(a[0:10])
  foo(0);
  // expected-error@+2 {{unexpected OpenMP clause 'private' in directive '#pragma omp target_data'}}
  // expected-error@+1 {{unexpected OpenMP clause 'allocate' in directive '#pragma omp target_data'}}
#pragma omp target data map(tofrom : a[0:10]) private(x) allocate(omp_default_mem_alloc : x)
  foo(0);
  // The locator has a side effect, which would be lost.
  // expected-error@+2 {{unexpected OpenMP clause 'depend' in directive '#pragma omp target_data'}}
  // expected-error@+1 {{unexpected OpenMP clause 'nowait' in directive '#pragma omp target_data'}}
#pragma omp target data map(tofrom : a[0:1]) depend(in : a[get_index()]) nowait
  foo(a[0]);
  // expected-error@+1 {{unexpected OpenMP clause 'detach' in directive '#pragma omp target_data'}}
#pragma omp target data map(tofrom : a[0:10]) detach(evt)
  foo(0);
  // expected-error@+2 {{unexpected OpenMP clause 'firstprivate' in directive '#pragma omp target_data'}}
  // expected-error@+1 {{unexpected OpenMP clause 'nowait' in directive '#pragma omp target_data'}}
#pragma omp target data map(tofrom : a[0:10]) firstprivate(x) nowait
  foo(x);
#pragma omp taskgroup task_reduction(+ : x)
  // expected-error@+1 {{unexpected OpenMP clause 'in_reduction' in directive '#pragma omp target_data'}}
#pragma omp target data map(tofrom : a[0:10]) in_reduction(+ : x)
  foo(x);
  // expected-error@+1 {{unexpected OpenMP clause 'mergeable' in directive '#pragma omp target_data'}}
#pragma omp target data map(tofrom : a[0:10]) mergeable
  foo(0);
  // expected-error@+1 {{unexpected OpenMP clause 'nogroup' in directive '#pragma omp target_data'}}
#pragma omp target data map(tofrom : a[0:10]) nogroup
  foo(0);
  // expected-error@+1 {{unexpected OpenMP clause 'priority' in directive '#pragma omp target_data'}}
#pragma omp target data map(tofrom : a[0:10]) priority(2)
  foo(0);
  // expected-error@+1 {{unexpected OpenMP clause 'shared' in directive '#pragma omp target_data'}}
#pragma omp target data map(tofrom : a[0:10]) shared(x)
  foo(x);

  // expected-error@+1 {{unexpected OpenMP clause 'nowait' in directive '#pragma omp target_data'}}
#pragma omp target data map(tofrom : a[0:10]) nowait(y)
  foo(0);

  // Clauses from before 6.0 are fine.
#pragma omp target data map(tofrom : a[0:10]) if(y) device(0) default(shared)
  foo(0);
}
