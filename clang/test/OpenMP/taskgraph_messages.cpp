// RUN: %clang_cc1 -verify=expected,omp51 -fopenmp -fopenmp-version=51 -ferror-limit 100 -o - %s
// RUN: %clang_cc1 -verify=expected,omp60 -fopenmp -fopenmp-version=60 -ferror-limit 100 -o - %s
// RUN: %clang_cc1 -verify=expected,omp60 -fopenmp -fopenmp-version=60 -ferror-limit 100 -DOMP60 -o - %s
// RUN: %clang_cc1 -verify=expected,omp60 -fopenmp-simd -fopenmp-version=60 -ferror-limit 100 -DOMP60 -o - %s

void foo();

int main() {
  int data[10];
#pragma omp taskgraph map(tofrom: data[0:10]) // expected-error {{unexpected OpenMP clause 'map' in directive '#pragma omp taskgraph'}} omp51-error {{unexpected OpenMP directive '#pragma omp taskgraph'}}
  {
  }
#pragma omp taskgraph depend(inout: data) // expected-error {{unexpected OpenMP clause 'depend' in directive '#pragma omp taskgraph'}} omp51-error {{unexpected OpenMP directive '#pragma omp taskgraph'}}
  {
  }
#pragma omp taskgraph if(taskgraph: 1) // omp51-error {{unexpected OpenMP directive '#pragma omp taskgraph'}}
  {
  }
#pragma omp taskgraph if(cancel: 1) // omp51-error {{unexpected OpenMP directive '#pragma omp taskgraph'}} expected-error {{directive name modifier 'cancel' is not allowed for '#pragma omp taskgraph'}}
  {
  }
  return 0;
}

#ifdef OMP60

// Clauses.

void clauses(int n) {
#pragma omp taskgraph nogroup nogroup // omp60-error {{directive '#pragma omp taskgraph' cannot contain more than one 'nogroup' clause}}
  { foo(); }
#pragma omp taskgraph if(n) if(n) // omp60-error {{directive '#pragma omp taskgraph' cannot contain more than one 'if' clause}}
  { foo(); }
#pragma omp taskgraph if(taskgraph: n) if(n) // omp60-error {{no more 'if' clause is allowed}} omp60-note {{previous clause with directive name modifier specified here}}
  { foo(); }
#pragma omp taskgraph if( // omp60-error {{expected expression}} omp60-error {{expected ')'}} omp60-note {{to match this '('}}
  { foo(); }
#pragma omp taskgraph if() // omp60-error {{expected expression}}
  { foo(); }
#pragma omp taskgraph unknown // omp60-warning {{extra tokens at the end of '#pragma omp taskgraph' are ignored}}
  { foo(); }
}

// The associated statement.

void no_statement() {
  {
#pragma omp taskgraph
  } // omp60-error {{expected statement}}
}

#pragma omp taskgraph // omp60-error {{unexpected OpenMP directive '#pragma omp taskgraph'}}
int at_file_scope;

struct S {
#pragma omp taskgraph // omp60-error {{unexpected OpenMP directive '#pragma omp taskgraph'}}
  int member;
};

// Jumps into and out of the region.

int jumps(int n) {
#pragma omp taskgraph
  {
    goto out; // omp60-error {{use of undeclared label 'out'}}
  }
out:
  goto in; // omp60-error {{use of undeclared label 'in'}}
#pragma omp taskgraph
  {
in:
    foo();
  }
#pragma omp taskgraph
  {
    return 1; // omp60-error {{cannot return from OpenMP region}}
  }
  for (int i = 0; i < n; ++i) {
#pragma omp taskgraph
    {
      break; // omp60-error {{'break' statement not in loop or switch statement}}
    }
#pragma omp taskgraph
    {
      continue; // omp60-error {{'continue' statement not in loop statement}}
    }
  }
  switch (n) {
#pragma omp taskgraph
  {
  case 1: // omp60-error {{'case' statement not in switch statement}}
    foo();
  }
  }
  return 0;
}

// A taskgraph construct may be nested in other constructs.

void nesting() {
#pragma omp parallel
#pragma omp taskgraph
  { foo(); }
#pragma omp parallel
#pragma omp single
#pragma omp taskgraph
  { foo(); }
#pragma omp target
#pragma omp taskgraph
  { foo(); }
#pragma omp task
#pragma omp taskgraph
  { foo(); }
}

#endif
