// RUN: %clang_cc1 -verify=expected,omp60 -fopenmp -fopenmp-version=60 \
// RUN:   -fopenmp-target-data-task -fsyntax-only \
// RUN:   -std=c++20 -Wno-vla-cxx-extension -DOMP60 %s
// RUN: %clang_cc1 -verify=expected,omp52 -fopenmp -fopenmp-version=52 \
// RUN:   -fsyntax-only -std=c++20 \
// RUN:   -Wno-vla-cxx-extension %s

// From OpenMP 6.0 the structured block of a 'target data' runs in an explicit
// task, B. So the task restrictions apply to the block and to the clauses of
// B: nesting, reduction variables of an enclosing region, 'default' and
// 'detach' with 'mergeable'. B is a sharing task, so with no 'default' clause
// its variables are shared and need no data-sharing clause. Below 6.0 the
// block is not a task and none of this is diagnosed.

// omp52-no-diagnostics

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
int g;
void foo(int);

void nesting(int *a) {
#pragma omp parallel
  {
#pragma omp target data map(tofrom : a[0:1])
    {
      // omp60-error@+1 {{region cannot be closely nested inside 'target_data' region}}
#pragma omp barrier
      // omp60-error@+1 {{region cannot be closely nested inside 'target_data' region; perhaps you forget to enclose 'omp for' directive into a parallel region?}}
#pragma omp for
      for (int i = 0; i < 10; ++i)
        foo(i);
      // omp60-error@+1 {{region cannot be closely nested inside 'target_data' region}}
#pragma omp masked
      foo(0);
      // omp60-error@+1 {{region cannot be closely nested inside 'target_data' region}}
#pragma omp scope
      foo(0);
      // A parallel region inside B is fine.
#pragma omp parallel for
      for (int i = 0; i < 10; ++i)
        foo(i);
    }
  }
}

void reduction_access(int *a) {
  int x = 0;
  // omp60-note@+1 {{defined as reduction}}
#pragma omp parallel reduction(+ : x)
  {
#pragma omp target data map(tofrom : a[0:1])
    // omp60-error@+1 {{reduction variables may not be accessed in an explicit task}}
    foo(x);
  }
}

#ifdef OMP60
void shared_by_default(int *a, int x) {
  // No 'default' clause: x and g are shared in B.
#pragma omp target data map(tofrom : a[0:1])
  {
    foo(x);
    g++;
  }
#pragma omp target data map(tofrom : a[0:1]) nowait
  {
    foo(x);
    g++;
  }
}

void default_none(int *a, int x) {
  // omp60-note@+1 {{explicit data sharing attribute requested here}}
#pragma omp target data map(tofrom : a[0:1]) default(none)
  // omp60-error@+1 {{variable 'x' must have explicitly specified data sharing attributes}}
  foo(x);
#pragma omp target data map(tofrom : a[0:1]) default(none) shared(x)
  foo(x);
}

void default_firstprivate_global(int *a) {
  // omp60-note@+1 {{explicit data sharing attribute requested here}}
#pragma omp target data map(tofrom : a[0:1]) nowait default(firstprivate)
  // omp60-error@+1 {{variable 'g' must have explicitly specified data sharing attributes}}
  g++;
  // omp60-note@+1 {{explicit data sharing attribute requested here}}
#pragma omp target data map(tofrom : a[0:1]) default(private)
  // omp60-error@+1 {{variable 'g' must have explicitly specified data sharing attributes}}
  g++;
#pragma omp target data map(tofrom : a[0:1]) default(firstprivate) shared(g)
  g++;
}

void reduction_firstprivate(int *a) {
  int x = 0;
  // The firstprivate clause is rejected, so the access in the block is
  // diagnosed too, as on a task.
  // omp60-note@+1 2 {{defined as reduction}}
#pragma omp parallel reduction(+ : x)
  {
    // omp60-error@+1 {{argument of a reduction clause of a parallel construct must not appear in a firstprivate clause on a task construct}}
#pragma omp target data map(tofrom : a[0:1]) firstprivate(x)
    // omp60-error@+1 {{reduction variables may not be accessed in an explicit task}}
    foo(x);
  }
}

void detach_mergeable(int *a, omp_event_handle_t evt) {
  // omp60-error@+2 {{'mergeable' and 'detach' clause are mutually exclusive and may not appear on the same directive}}
  // omp60-note@+1 {{'detach' clause is specified here}}
#pragma omp target data map(tofrom : a[0:1]) detach(evt) mergeable
  foo(0);
  // omp60-error@+2 {{'detach' and 'mergeable' clause are mutually exclusive and may not appear on the same directive}}
  // omp60-note@+1 {{'mergeable' clause is specified here}}
#pragma omp target data map(tofrom : a[0:1]) mergeable detach(evt)
  foo(0);
}

// A variably modified type can't be private or firstprivate on B, as on a
// task, whether the clause is explicit or comes from 'default'.
void vla(int *a, int n) {
  // omp60-note@+1 4 {{'v' defined here}}
  int v[n];
  // omp60-error@+1 {{arguments of OpenMP clause 'firstprivate' in '#pragma omp target_data' directive cannot be of variably-modified type 'int[n]'}}
#pragma omp target data map(tofrom : a[0:1]) nowait firstprivate(v)
  foo(v[0]);
  // omp60-error@+1 {{arguments of OpenMP clause 'private' in '#pragma omp target_data' directive cannot be of variably-modified type 'int[n]'}}
#pragma omp target data map(tofrom : a[0:1]) private(v)
  foo(v[0]);
  // omp60-error@+1 {{arguments of OpenMP clause 'firstprivate' in '#pragma omp target_data' directive cannot be of variably-modified type 'int[n]'}}
#pragma omp target data map(tofrom : a[0:1]) nowait default(firstprivate)
  foo(v[0]);
#pragma omp target data map(tofrom : a[0:1]) default(private)
  // omp60-error@+1 {{arguments of OpenMP clause 'private' in '#pragma omp target_data' directive cannot be of variably-modified type 'int[n]'}}
  foo(v[0]);
  // With no 'default' clause, v is shared, which is fine.
#pragma omp target data map(tofrom : a[0:1]) nowait
  foo(v[0]);
  // A VLA in 'depend' or 'map' is fine too: the locator is evaluated at the
  // encounter, and 'default' doesn't apply to it.
#pragma omp target data map(tofrom : a[0:1]) nowait depend(inout : v[0:n])
  foo(v[0]);
#pragma omp target data map(tofrom : a[0:1]) default(firstprivate) depend(in : v)
  foo(0);
#pragma omp target data map(tofrom : a[0:1]) default(none) depend(in : v)
  foo(0);
#pragma omp target data map(tofrom : v) nowait depend(out : v)
  foo(v[0]);
}

// An allocator with the 'thread' trait has unspecified behavior on B, as on
// a task.
void allocate_thread(int *a, int x) {
  // omp60-warning@+1 {{allocator with the 'thread' trait access has unspecified behavior on 'target_data' directive}}
#pragma omp target data map(tofrom : a[0:1]) private(x) allocate(omp_thread_mem_alloc : x)
  foo(x);
}

// The C++ cases: a structured binding goes through the same data-sharing
// checks as any other variable, and an 'in_reduction' item must be
// addressable, as on a task.
void use(int);
struct Pair {
  int x, y;
};

void binding_default_none(int *a) {
  auto [x, y] = Pair{1, 2};
  // omp60-note@+1 {{explicit data sharing attribute requested here}}
#pragma omp target data map(tofrom : a[0:1]) nowait default(none)
  // omp60-error@+1 {{variable 'x' must have explicitly specified data sharing attributes}}
  use(x);
#pragma omp target data map(tofrom : a[0:1]) nowait default(none) shared(x)
  use(x);
}

void binding_no_default(int *a) {
  auto [x, y] = Pair{1, 2};
  // With no 'default' clause, x is shared.
#pragma omp target data map(tofrom : a[0:1]) nowait
  use(x);
}

struct S {
  int b : 32;
  void bitfield(int *a) {
    // omp60-error@+1 {{expected addressable reduction item for the task-based directives}}
#pragma omp taskgroup task_reduction(+ : b)
    {
      // omp60-error@+1 {{expected addressable reduction item for the task-based directives}}
#pragma omp target data map(tofrom : a[0:1]) in_reduction(+ : b)
      use(b);
    }
  }
};

// A use_device_ptr item has a private pointer, but clang does not connect it
// to 'allocate' yet. So the item is reported as having no private copy.
void allocate_use_device_ptr(int *p) {
  // omp60-error@+2 {{the referenced item is not found in any private clause on the same directive}}
#pragma omp target data map(tofrom : p[0:1]) use_device_ptr(p) \
    allocate(omp_default_mem_alloc : p)
  use(*p);
}
#endif // OMP60
