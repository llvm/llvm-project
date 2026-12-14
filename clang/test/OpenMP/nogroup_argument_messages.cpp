// RUN: %clang_cc1 -verify=expected,omp60 -fopenmp -fopenmp-version=60 -fsyntax-only %s
// RUN: %clang_cc1 -verify=expected,omp60 -fopenmp-simd -fopenmp-version=60 -fsyntax-only %s
// RUN: %clang_cc1 -verify=expected,omp52 -fopenmp -fopenmp-version=52 -fsyntax-only %s
// RUN: %clang_cc1 -verify=expected,omp52 -fopenmp-simd -fopenmp-version=52 -fsyntax-only %s

// OpenMP 6.0 allows an argument on 'nogroup', but the clause has no storage
// for it yet. From 6.0 the argument is an error, and the clauses after it are
// still parsed: 'no_such_var', which is not declared, is diagnosed in the next
// clause too. Below 6.0 the argument gets the usual extra-tokens warning and
// the rest of the directive is ignored, as for 'nowait'.

void foo(int);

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

  // A bare 'nogroup' is fine in every version.
#pragma omp taskloop nogroup
  for (int i = 0; i < 10; ++i)
    foo(i);
}

// Combined directives take the same path.
void test_combined(bool b) {
  // omp60-error@+2 {{the argument of the 'nogroup' clause is not supported yet}}
  // omp52-warning@+1 {{extra tokens at the end of '#pragma omp parallel masked taskloop simd' are ignored}}
#pragma omp parallel masked taskloop simd nogroup(b)
  for (int i = 0; i < 10; ++i)
    foo(i);

  // omp60-error@+3 {{the argument of the 'nogroup' clause is not supported yet}}
  // omp60-error@+2 {{use of undeclared identifier 'no_such_var'}}
  // omp52-warning@+1 {{extra tokens at the end of '#pragma omp master taskloop' are ignored}}
#pragma omp master taskloop nogroup(true) num_tasks(no_such_var)
  for (int i = 0; i < 10; ++i)
    foo(i);
}
