// RUN: %clang_cc1 -fopenmp -triple x86_64-linux-gnu -fclangir %s -verify -emit-cir -o -

void clash(void);

void do_things() {
  int i;
  // A leaf that reports a not-yet-implemented clause emits no op at all, rather
  // than one that silently ignores the clause.
  int a, b;
  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP PARALLEL 'firstprivate' clause}}
#pragma omp parallel shared(a) firstprivate(b)
  {}

  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP SINGLE 'copyprivate' clause}}
#pragma omp single copyprivate(a)
  {}

  // A clause routed through construct decomposition but not yet emittable must
  // still be diagnosed by the leaf emitter's NYI handling.
  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP TARGET 'private' clause}}
#pragma omp target private(i)
  {}

  // Decomposition can also synthesize a clause that the user did not write and
  // that has no Clang AST node to drive its emitter.
  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP synthesized 'firstprivate' clause from construct decomposition}}
#pragma omp target
  { i = 1; }
}

// Only 'atomic update' is implemented. The other kinds, and the memory-order
// clauses, are diagnosed rather than emitted as an update.
void atomic_kinds(int *p) {
  int v, x = 0;
  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP atomic read}}
#pragma omp atomic read
  v = x;

  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP atomic write}}
#pragma omp atomic write
  x = v;

  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP ATOMIC 'capture' clause}}
#pragma omp atomic capture
  v = x++;

  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP ATOMIC 'seq_cst' clause}}
#pragma omp atomic seq_cst
  x++;

  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP ATOMIC 'release' clause}}
#pragma omp atomic update release
  x++;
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

void atomic_conflicting_hint(int x) {
  // expected-error@+1{{ClangIR code gen Not Yet Implemented: OpenMP atomic 'hint' combining conflicting sync hints}}
#pragma omp atomic hint(3)
  x++;
}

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

  // A continue that targets a loop nested in the body is supported.
#pragma omp for
  for (int i = 0; i < 10; ++i) {
    for (int j = 0; j < 10; ++j) {
      if (j == 3) continue;
      a[j] = i;
    }
  }
}
