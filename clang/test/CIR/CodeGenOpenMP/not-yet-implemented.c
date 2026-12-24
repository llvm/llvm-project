// RUN: %clang_cc1 -fopenmp -triple x86_64-linux-gnu -fclangir %s -verify -emit-cir -o -

void clash(void);

void do_things() {
  int i;
  // A directive that reports a not-yet-implemented clause emits no op at all,
  // rather than one that silently ignores the clause.
  int a, b;
  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP PARALLEL 'firstprivate' clause}}
#pragma omp parallel shared(a) firstprivate(b)
  {}

  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP SINGLE 'copyprivate' clause}}
#pragma omp single copyprivate(a)
  {}

  // A clause routed through construct decomposition but not yet emittable must
  // still be diagnosed by the directive emitter's NYI handling.
  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP TARGET 'private' clause}}
#pragma omp target private(i)
  {}

  // Decomposition can also synthesize a clause that the user did not write and
  // that has no Clang AST node to drive its emitter.
  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP synthesized 'firstprivate' clause from construct decomposition}}
#pragma omp target
  { i = 1; }

  // The teams construct supports no clauses yet, so every `teams` clause is
  // reported as not-yet-implemented.
  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP TEAMS 'num_teams' clause}}
#pragma omp teams num_teams(4)
  {}

  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP TEAMS 'thread_limit' clause}}
#pragma omp teams thread_limit(8)
  {}

  // The distribute construct supports no clauses yet, so every
  // `distribute` clause is reported as not-yet-implemented.
  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP DISTRIBUTE 'dist_schedule' clause}}
#pragma omp teams distribute dist_schedule(static)
  for (int j = 0; j < 10; j++) {
  }

  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP DISTRIBUTE 'collapse' clause}}
#pragma omp teams distribute collapse(1)
  for (int j = 0; j < 10; j++) {
  }

  // The composite `distribute parallel for` construct routes clauses to its
  // `distribute` and `for` directives, both of which report every clause as
  // not-yet-implemented.
  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP DISTRIBUTE 'dist_schedule' clause}}
#pragma omp teams distribute parallel for dist_schedule(static)
  for (int j = 0; j < 10; j++) {
  }

  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP FOR 'schedule' clause}}
#pragma omp teams distribute parallel for schedule(static)
  for (int j = 0; j < 10; j++) {
  }
}

void use_clash() {
  clash();
  // A critical name shares the symbol table with functions.
  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP critical name that clashes with another symbol}}
#pragma omp critical(clash)
  {}
}

void conflicting_hint() {
  // Sema accepts uncontended (1) together with contended (2), but the omp
  // dialect rejects it.
  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP critical 'hint' combining conflicting sync hints}}
#pragma omp critical(conflict) hint(3)
  {}
}

int getStep(void);

void loop_continue(int *a) {
#pragma omp parallel for
  for (int i = 0; i < 10; ++i) {
    // expected-error@+1{{ClangIR code gen Not Yet Implemented: continue in an OpenMP loop body}}
    if (i == 3) continue;
    a[i] = i;
  }

  // Diagnosed before the SPMD omp.target is created, so no target is left
  // behind without its omp.loop_nest.
  int s = 0;
#pragma omp target parallel for map(tofrom: s)
  for (int i = 0; i < 10; ++i) {
    // expected-error@+1{{ClangIR code gen Not Yet Implemented: continue in an OpenMP loop body}}
    if (i == 3) continue;
  }

#pragma omp target teams distribute map(tofrom: s)
  for (int i = 0; i < 10; ++i) {
    // expected-error@+1{{ClangIR code gen Not Yet Implemented: continue in an OpenMP loop body}}
    if (i == 3) continue;
  }

#pragma omp target teams distribute parallel for map(tofrom: s)
  for (int i = 0; i < 10; ++i) {
    // expected-error@+1{{ClangIR code gen Not Yet Implemented: continue in an OpenMP loop body}}
    if (i == 3) continue;
  }

  // The trip count of a `distribute` loop is always host-evaluated, so bounds
  // with side effects can't fall back to a generic kernel.
  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP target distribute loop bounds with side effects}}
#pragma omp target teams distribute map(tofrom: s)
  for (int i = 0; i < 10; i += getStep())
    s += i;

  // A continue that targets a loop nested in the body is supported.
#pragma omp for
  for (int i = 0; i < 10; ++i) {
    for (int j = 0; j < 10; ++j) {
      if (j == 3) continue;
      a[j] = i;
    }
  }
}

int global_sum;

void reductions(int *p) {
  int s = 0;
  int arr[4] = {0};
  _Bool b = 1;

  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP reduction modifier}}
#pragma omp parallel for reduction(task, + : s)
  for (int i = 0; i < 10; ++i)
    s += i;

  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP reduction on global or static variable}}
#pragma omp parallel for reduction(+ : global_sum)
  for (int i = 0; i < 10; ++i)
    global_sum += i;

  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP reduction on non-variable}}
#pragma omp parallel for reduction(+ : p[0:4])
  for (int i = 0; i < 10; ++i)
    p[i % 4] += i;

  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP reduction on non-scalar variable}}
#pragma omp parallel for reduction(+ : arr)
  for (int i = 0; i < 10; ++i)
    arr[i % 4] += i;

  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP reduction on unsupported scalar type}}
#pragma omp parallel for reduction(&& : b)
  for (int i = 0; i < 10; ++i)
    b = b && i;
}
