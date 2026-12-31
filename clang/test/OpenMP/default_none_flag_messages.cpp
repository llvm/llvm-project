// RUN: %clang_cc1 -verify=expected,omp5 -fopenmp -fopenmp-version=52 -fopenmp-default-none -ferror-limit 100 -o - %s
// RUN: %clang_cc1 -verify=expected,omp6 -fopenmp -fopenmp-version=60 -fopenmp-default-none -ferror-limit 100 -o - %s
// RUN: %clang_cc1 -verify=none -fopenmp -fopenmp-version=60 -ferror-limit 100 -o - %s

// Test that -fopenmp-default-none behaves as if 'default(none)' was specified
// on all directives that allow the 'default' clause.

// none-no-diagnostics

void foo(int);

void parallel_region(int n) {
  int x = 0;
#pragma omp parallel // expected-note {{explicit data sharing attribute requested here}}
  ++x; // expected-error {{variable 'x' must have explicitly specified data sharing attributes}}

#pragma omp parallel shared(x)
  ++x;

#pragma omp parallel private(x) firstprivate(n)
  x = n;
}

void task_teams_taskloop(int n) {
  int x = 0;
#pragma omp task // expected-note {{explicit data sharing attribute requested here}}
  ++x; // expected-error {{variable 'x' must have explicitly specified data sharing attributes}}

#pragma omp teams // expected-note {{explicit data sharing attribute requested here}}
  ++x; // expected-error {{variable 'x' must have explicitly specified data sharing attributes}}

#pragma omp taskloop // expected-note 2 {{explicit data sharing attribute requested here}}
  for (int i = 0; i < n; ++i) // expected-error {{variable 'n' must have explicitly specified data sharing attributes}}
    ++x; // expected-error {{variable 'x' must have explicitly specified data sharing attributes}}
}

// The loop iteration variable is predetermined private.
void combined(int *a, int n) {
#pragma omp parallel for shared(a, n)
  for (int i = 0; i < n; ++i)
    a[i] = i;

#pragma omp parallel for shared(a) // expected-note {{explicit data sharing attribute requested here}}
  for (int i = 0; i < n; ++i) // expected-error {{variable 'n' must have explicitly specified data sharing attributes}}
    a[i] = n;
}

// An explicit 'default' clause overrides -fopenmp-default-none.
void explicit_default() {
  int x = 0;
#pragma omp parallel default(shared)
  ++x;

#pragma omp parallel default(firstprivate)
  ++x;

#pragma omp parallel default(none) shared(x)
  ++x;
}

// Directives that do not allow the 'default' clause are not affected.
void no_default_clause(int *a, int n) {
  int x = 0;
#pragma omp for
  for (int i = 0; i < n; ++i)
    a[i] = x;

#pragma omp single
  x = n;

#pragma omp sections
  {
#pragma omp section
    x = n;
  }

#pragma omp simd
  for (int i = 0; i < n; ++i)
    a[i] = x;

#pragma omp target data map(tofrom: a[0:n])
  a[0] = n;
}

// The 'default' clause is only allowed on target constructs since OpenMP 6.0,
// where 'default(none)' is equivalent to 'defaultmap(none)'.
void target_region(int *a, int n) {
  int x = 0;
#pragma omp target // omp6-note 2 {{explicit data sharing attribute, data mapping attribute, or is_device_ptr clause requested here}}
  x = n; // omp6-error {{variable 'x' must have explicitly specified data sharing attributes, data mapping attributes, or in an is_device_ptr clause}} omp6-error {{variable 'n' must have explicitly specified data sharing attributes, data mapping attributes, or in an is_device_ptr clause}}

#pragma omp target map(tofrom: x) firstprivate(n)
  x = n;

  // An explicit 'defaultmap' clause takes precedence for its category.
#pragma omp target defaultmap(tofrom: scalar)
  x = n;

#pragma omp target default(shared) // omp5-error {{unexpected OpenMP clause 'default' in directive '#pragma omp target'}}
  x = n;
}

template <typename T>
void templ(T t) {
  T x = t;
#pragma omp parallel // expected-note {{explicit data sharing attribute requested here}}
  foo(x); // expected-error {{variable 'x' must have explicitly specified data sharing attributes}}
}

void inst() { templ<int>(1); } // expected-note {{in instantiation of function template specialization 'templ<int>' requested here}}
