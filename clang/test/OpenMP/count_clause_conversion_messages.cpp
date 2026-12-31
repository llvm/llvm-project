// RUN: %clang_cc1 -fopenmp -triple x86_64-unknown-linux-gnu -fsyntax-only -verify %s

// Reject invalid counts without adding a diagnostic from the conversion to the
// runtime type. In particular, a pointer must not also be diagnosed as an
// invalid pointer-to-int conversion.
void invalid_counts(double value, int *ptr) {
#pragma omp teams num_teams(value) // expected-error {{expression must have integral or unscoped enumeration type, not 'double'}}
  {}
#pragma omp teams thread_limit(value) // expected-error {{expression must have integral or unscoped enumeration type, not 'double'}}
  {}
#pragma omp parallel num_threads(value) // expected-error {{expression must have integral or unscoped enumeration type, not 'double'}}
  {}
#pragma omp teams num_teams(ptr) // expected-error {{expression must have integral or unscoped enumeration type, not 'int *'}}
  {}
#pragma omp teams thread_limit(ptr) // expected-error {{expression must have integral or unscoped enumeration type, not 'int *'}}
  {}
#pragma omp parallel num_threads(ptr) // expected-error {{expression must have integral or unscoped enumeration type, not 'int *'}}
  {}
}

// Positivity and lower-bound validation must still precede runtime conversion.
void invalid_bounds() {
#pragma omp teams num_teams(0LL) // expected-error {{argument to 'num_teams' clause must be a strictly positive integer value}}
  {}
#pragma omp teams thread_limit(-1LL) // expected-error {{argument to 'thread_limit' clause must be a strictly positive integer value}}
  {}
#pragma omp parallel num_threads(0LL) // expected-error {{argument to 'num_threads' clause must be a strictly positive integer value}}
  {}
#pragma omp teams num_teams(4294967297ULL : 2ULL) // expected-error {{lower bound is greater than upper bound in 'num_teams' clause}}
  {}
}

// Validate positivity before conversion to the runtime's signed 32-bit type.
void valid_wide_counts() {
#pragma omp teams num_teams(4294967296ULL)
  {}
#pragma omp teams thread_limit(4294967296ULL)
  {}
#pragma omp parallel num_threads(4294967296ULL)
  {}
#pragma omp teams num_teams(2147483648ULL)
  {}
#pragma omp teams thread_limit(2147483648ULL)
  {}
#pragma omp parallel num_threads(2147483648ULL)
  {}

  // The separate lower bound must also be validated before conversion.
#pragma omp teams num_teams(4294967296ULL : 4294967297ULL)
  {}
}
