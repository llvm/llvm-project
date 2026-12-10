// RUN: %clang_cc1 -verify=expected,omp60 -fopenmp -fopenmp-version=60 \
// RUN:   -fopenmp-target-data-task -fsyntax-only %s
// RUN: %clang_cc1 -verify=expected,omp52 -fopenmp -fopenmp-version=52 \
// RUN:   -fsyntax-only %s

// OpenMP 6.0 allows an argument on 'nogroup' and 'mergeable', but the clauses
// have no storage for it yet. From 6.0 the argument is an error, and the
// clauses after it are still parsed: 'no_such_var', which is not declared,
// is diagnosed in the next clause too. Below 6.0 the argument gets the usual
// extra-tokens warning and the rest of the directive is ignored, as for
// 'nowait'.

void foo(int);

void test_task(bool b) {
  // omp60-error@+2 {{the argument of the 'mergeable' clause is not supported yet}}
  // omp52-warning@+1 {{extra tokens at the end of '#pragma omp task' are ignored}}
#pragma omp task mergeable(b)
  foo(0);

  // omp60-error@+3 {{the argument of the 'mergeable' clause is not supported yet}}
  // omp60-error@+2 {{use of undeclared identifier 'no_such_var'}}
  // omp52-warning@+1 {{extra tokens at the end of '#pragma omp task' are ignored}}
#pragma omp task mergeable(false) depend(in : no_such_var)
  foo(0);

  // A bare 'mergeable' is fine in every version.
#pragma omp task mergeable
  foo(0);
}

void test_taskloop(bool b) {
  // omp60-error@+2 {{the argument of the 'nogroup' clause is not supported yet}}
  // omp52-warning@+1 {{extra tokens at the end of '#pragma omp taskloop' are ignored}}
#pragma omp taskloop nogroup(b)
  for (int i = 0; i < 10; ++i)
    foo(i);

  // omp60-error@+3 {{the argument of the 'nogroup' clause is not supported yet}}
  // omp60-error@+2 {{use of undeclared identifier 'no_such_var'}}
  // omp52-warning@+1 {{extra tokens at the end of '#pragma omp taskloop' are ignored}}
#pragma omp taskloop nogroup(b) grainsize(no_such_var)
  for (int i = 0; i < 10; ++i)
    foo(i);

  // omp60-error@+3 {{the argument of the 'mergeable' clause is not supported yet}}
  // omp60-error@+2 {{the argument of the 'nogroup' clause is not supported yet}}
  // omp52-warning@+1 {{extra tokens at the end of '#pragma omp taskloop' are ignored}}
#pragma omp taskloop mergeable(true) nogroup(b)
  for (int i = 0; i < 10; ++i)
    foo(i);

  // A bare 'nogroup' is fine in every version.
#pragma omp taskloop nogroup
  for (int i = 0; i < 10; ++i)
    foo(i);
}

void test_target_data(int *a, bool b) {
  // 'nogroup' and 'mergeable' are allowed on 'target data' only from 6.0.
  // omp60-error@+3 {{the argument of the 'nogroup' clause is not supported yet}}
  // omp52-error@+2 {{unexpected OpenMP clause 'nogroup' in directive '#pragma omp target data'}}
  // omp52-warning@+1 {{extra tokens at the end of '#pragma omp target data' are ignored}}
#pragma omp target data map(tofrom : a[0:10]) nogroup(b)
  foo(0);

  // omp60-error@+4 {{the argument of the 'mergeable' clause is not supported yet}}
  // omp60-error@+3 {{use of undeclared identifier 'no_such_var'}}
  // omp52-error@+2 {{unexpected OpenMP clause 'mergeable' in directive '#pragma omp target data'}}
  // omp52-warning@+1 {{extra tokens at the end of '#pragma omp target data' are ignored}}
#pragma omp target data map(tofrom : a[0:10]) mergeable(false) depend(in : no_such_var)
  foo(0);

  // omp52-error@+2 {{unexpected OpenMP clause 'nogroup' in directive '#pragma omp target data'}}
  // omp52-error@+1 {{unexpected OpenMP clause 'mergeable' in directive '#pragma omp target data'}}
#pragma omp target data map(tofrom : a[0:10]) nogroup mergeable
  foo(0);
}
