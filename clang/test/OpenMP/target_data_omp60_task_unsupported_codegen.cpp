// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=60 \
// RUN:   -fopenmp-target-data-task \
// RUN:   -fopenmp-targets=x86_64-unknown-linux-gnu \
// RUN:   -triple x86_64-unknown-linux-gnu -emit-llvm %s -o /dev/null

// Codegen does not lower these clauses of B, the task of an OpenMP 6.0
// 'target data', yet. It reports them instead of dropping them.

typedef unsigned long omp_event_handle_t;
typedef void **omp_impex_t;
extern const omp_impex_t omp_not_impex;
void foo(int);

void test(int *a, int x, omp_event_handle_t evt) {
  // expected-error@+1 {{cannot compile this 'detach' clause on 'target data' yet}}
#pragma omp target data map(tofrom : a[0:10]) detach(evt)
  foo(0);
  // expected-error@+1 {{cannot compile this 'affinity' clause on 'target data' yet}}
#pragma omp target data map(tofrom : a[0:10]) affinity(a[0:10])
  foo(0);
#pragma omp taskgroup task_reduction(+ : x)
  // expected-error@+1 {{cannot compile this 'in_reduction' clause on 'target data' yet}}
#pragma omp target data map(tofrom : a[0:10]) in_reduction(+ : x)
  foo(x);
  // A 'transparent' argument is not passed on to the runtime yet.
  // expected-error@+1 {{cannot compile this 'transparent' clause with an argument on 'target data' yet}}
#pragma omp target data map(tofrom : a[0:10]) transparent(omp_not_impex)
  foo(0);
  // A bare 'transparent' is the same as the default, transparent(omp_impex).
#pragma omp target data map(tofrom : a[0:10]) transparent
  foo(0);
}
