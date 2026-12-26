// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=61 -triple x86_64-unknown-unknown %s
// RUN: %clang_cc1 -verify -fopenmp-simd -fopenmp-version=61 -triple x86_64-unknown-unknown %s
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=61 -triple x86_64-unknown-unknown -fopenmp-targets=nvptx64 %s
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=61 -triple x86_64-unknown-unknown -fopenmp-targets=amdgpu-amd-amdhsa %s
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=52 -triple x86_64-unknown-unknown -DVERSION52 %s

void foo() {
}

#ifndef VERSION52
void bar(int N) { // expected-note 2 {{declared here}}
  // 1. Invalid syntax of the dims modifier.

#pragma omp target teams num_teams(dims 2: 4) // expected-error {{use of undeclared identifier 'dims'}}
  foo();

#pragma omp parallel num_threads(dims 2: 4) // expected-error {{missing ':' after num_threads modifier}}
  foo();

#pragma omp target thread_limit(dim(2) 4, 5)
  // expected-error@-1 {{use of undeclared identifier 'dim'}}
  // expected-error@-2 {{expected ',' or ')' in 'thread_limit' clause}}
  // expected-error@-3 {{unexpected number of expressions in 'thread_limit' clause (expected 1, have 3)}}
  foo();

#pragma omp parallel num_threads(dim(2) 4, 5)
  // expected-error@-1 {{use of undeclared identifier 'dim'}}
  // expected-error@-2 {{expected ',' or ')' in 'num_threads' clause}}
  // expected-error@-3 {{list of expressions for nested parallel regions in 'num_threads' clause is not yet supported}}
  foo();

#pragma omp target thread_limit(dims((2): 4, 5)
  // expected-error@-1 {{expected ')'}}
  // expected-error@-2 {{expected ')'}}
  // expected-note@-3 {{to match this '('}}
  // expected-note@-4 {{to match this '('}}
  // expected-error@-5 {{missing ':' after thread_limit modifier}}
  foo();

#pragma omp parallel num_threads(dims((2): 4, 5)
  // expected-error@-1 {{expected ')'}}
  // expected-error@-2 {{expected ')'}}
  // expected-note@-3 {{to match this '('}}
  // expected-note@-4 {{to match this '('}}
  // expected-error@-5 {{missing ':' after num_threads modifier}}
  foo();

#pragma omp target thread_limit(dims(2)): 4, 5)
  // expected-error@-1 {{missing ':' after thread_limit modifier}}
  // expected-warning@-2 {{extra tokens at the end of '#pragma omp target' are ignored}}
  foo();

#pragma omp parallel num_threads(dims(2)): 4, 5)
  // expected-error@-1 {{missing ':' after num_threads modifier}}
  // expected-warning@-2 {{extra tokens at the end of '#pragma omp parallel' are ignored}}
  foo();

#pragma omp target thread_limit(dims(2) 4, 5) // expected-error {{missing ':' after thread_limit modifier}}
  foo();

#pragma omp parallel num_threads(dims(2) 4, 5) // expected-error {{missing ':' after num_threads modifier}}
  foo();

#pragma omp target teams distribute num_teams(dims(): 4) // expected-error {{expected expression}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp parallel num_threads(dims(): 4)
  // expected-error@-1 {{expected expression}}
  // expected-error@-2 {{malformed 'dims' complex modifier in 'num_threads' clause}}
  foo();

#pragma omp parallel num_threads(dims: 4) // expected-error {{malformed 'dims' complex modifier in 'num_threads' clause}}
  foo();

  // 3. Incompatible modifiers.

#pragma omp target teams num_teams(dims(1),10:20) // expected-error {{'lower_bound' modifier cannot be specified with 'dims' modifier in 'num_teams' clause}}
  foo();

  // 2. Mismatching number of expressions.

#pragma omp target teams num_teams(dims(2): 4) // expected-error {{unexpected number of expressions in 'num_teams' clause (expected 2, have 1)}}
  foo();

#pragma omp target thread_limit(dims(1): 4, 5) // expected-error {{unexpected number of expressions in 'thread_limit' clause (expected 1, have 2)}}
  foo();

#pragma omp parallel num_threads(dims(2): 4) // expected-error {{unexpected number of expressions in 'num_threads' clause (expected 2, have 1)}}
  foo();

#pragma omp target teams distribute num_teams(dims(3): 4, 5) // expected-error {{unexpected number of expressions in 'num_teams' clause (expected 3, have 2)}}
  for (int i = 0; i < 10; ++i) {}

  // 3. Exceeding three dimensions.

#pragma omp target teams num_teams(dims(4): 1, 2, 3, 4) // expected-error {{maximum three expressions are supported in 'num_teams' clause}}
  foo();

#pragma omp target thread_limit(dims(4): 1, 2, 3, 4) // expected-error {{maximum three expressions are supported in 'thread_limit' clause}}
  foo();

#pragma omp parallel num_threads(dims(4): 1, 2, 3, 4) // expected-error {{maximum three expressions are supported in 'num_threads' clause}}
  foo();

#pragma omp target teams distribute thread_limit(dims(4): 1, 2, 3, 4) // expected-error {{maximum three expressions are supported in 'thread_limit' clause}}
  for (int i = 0; i < 10; ++i) {}

  // 4. Invalid use of dims when ompx_bare is present.

#pragma omp target teams ompx_bare num_teams(dims(2): 1, 2) thread_limit(1, 2, 3) // expected-error {{'ompx_bare' clause cannot be specified with 'dims' modifier in 'num_teams' and 'thread_limit' clauses}}
  foo();

#pragma omp target teams ompx_bare num_teams(1, 2, 3) thread_limit(dims(3): 1, 2, 3) // expected-error {{'ompx_bare' clause cannot be specified with 'dims' modifier in 'num_teams' and 'thread_limit' clauses}}
  foo();

  // 5. Number of dimensions in dims is invalid.

#pragma omp target teams num_teams(dims(N): 1, 2)
  // expected-error@-1 {{expression is not an integral constant expression}}
  // expected-note@-2 {{function parameter 'N' with unknown value cannot be used in a constant expression}}
  foo();

#pragma omp parallel num_threads(dims(N): 1, 2)
  // expected-error@-1 {{expression is not an integral constant expression}}
  // expected-note@-2 {{function parameter 'N' with unknown value cannot be used in a constant expression}}
  foo();

#pragma omp target thread_limit(dims(2.5): 1, 2) // expected-error {{integral constant expression must have integral or unscoped enumeration type, not 'double'}}
  foo();

#pragma omp parallel num_threads(dims(2.5): 1, 2) // expected-error {{integral constant expression must have integral or unscoped enumeration type, not 'double'}}
  foo();

#pragma omp target teams distribute num_teams(dims(0): 4) // expected-error {{argument to 'num_teams' clause must be a strictly positive integer value}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp target teams thread_limit(dims(-1): 4) // expected-error {{argument to 'thread_limit' clause must be a strictly positive integer value}}
  foo();

#pragma omp parallel num_threads(dims(0): 4) // expected-error {{argument to 'num_threads' clause must be a strictly positive integer value}}
  foo();

  // 6. Coverage of directives.

#pragma omp target teams num_teams(dims(2): 4) // expected-error {{unexpected number of expressions in 'num_teams' clause (expected 2, have 1)}}
  foo();

#pragma omp target teams distribute num_teams(dims(2): 4) // expected-error {{unexpected number of expressions in 'num_teams' clause (expected 2, have 1)}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp target teams distribute parallel for num_teams(dims(2): 4) // expected-error {{unexpected number of expressions in 'num_teams' clause (expected 2, have 1)}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp target teams distribute parallel for simd num_teams(dims(2): 4) // expected-error {{unexpected number of expressions in 'num_teams' clause (expected 2, have 1)}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp target teams distribute simd num_teams(dims(2): 4) // expected-error {{unexpected number of expressions in 'num_teams' clause (expected 2, have 1)}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp target teams loop num_teams(dims(2): 4) // expected-error {{unexpected number of expressions in 'num_teams' clause (expected 2, have 1)}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp teams num_teams(dims(2): 4) // expected-error {{unexpected number of expressions in 'num_teams' clause (expected 2, have 1)}}
  foo();

#pragma omp teams distribute num_teams(dims(2): 4) // expected-error {{unexpected number of expressions in 'num_teams' clause (expected 2, have 1)}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp teams distribute simd num_teams(dims(2): 4) // expected-error {{unexpected number of expressions in 'num_teams' clause (expected 2, have 1)}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp teams distribute parallel for simd num_teams(dims(2): 4) // expected-error {{unexpected number of expressions in 'num_teams' clause (expected 2, have 1)}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp teams distribute parallel for num_teams(dims(2): 4) // expected-error {{unexpected number of expressions in 'num_teams' clause (expected 2, have 1)}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp teams loop num_teams(dims(2): 4) // expected-error {{unexpected number of expressions in 'num_teams' clause (expected 2, have 1)}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp target thread_limit(dims(2): 4) // expected-error {{unexpected number of expressions in 'thread_limit' clause (expected 2, have 1)}}
  foo();

#pragma omp target parallel thread_limit(dims(2): 4) // expected-error {{unexpected number of expressions in 'thread_limit' clause (expected 2, have 1)}}
  foo();

#pragma omp target parallel for thread_limit(dims(2): 4) // expected-error {{unexpected number of expressions in 'thread_limit' clause (expected 2, have 1)}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp target parallel for simd thread_limit(dims(2): 4) // expected-error {{unexpected number of expressions in 'thread_limit' clause (expected 2, have 1)}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp target simd thread_limit(dims(2): 4) // expected-error {{unexpected number of expressions in 'thread_limit' clause (expected 2, have 1)}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp target teams thread_limit(dims(2): 4) // expected-error {{unexpected number of expressions in 'thread_limit' clause (expected 2, have 1)}}
  foo();

#pragma omp target teams distribute thread_limit(dims(2): 4) // expected-error {{unexpected number of expressions in 'thread_limit' clause (expected 2, have 1)}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp target teams distribute parallel for thread_limit(dims(2): 4) // expected-error {{unexpected number of expressions in 'thread_limit' clause (expected 2, have 1)}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp target teams distribute parallel for simd thread_limit(dims(2): 4) // expected-error {{unexpected number of expressions in 'thread_limit' clause (expected 2, have 1)}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp target teams distribute simd thread_limit(dims(2): 4) // expected-error {{unexpected number of expressions in 'thread_limit' clause (expected 2, have 1)}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp target teams loop thread_limit(dims(2): 4) // expected-error {{unexpected number of expressions in 'thread_limit' clause (expected 2, have 1)}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp target parallel loop thread_limit(dims(2): 4) // expected-error {{unexpected number of expressions in 'thread_limit' clause (expected 2, have 1)}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp teams thread_limit(dims(2): 4) // expected-error {{unexpected number of expressions in 'thread_limit' clause (expected 2, have 1)}}
  foo();

#pragma omp teams distribute thread_limit(dims(2): 4) // expected-error {{unexpected number of expressions in 'thread_limit' clause (expected 2, have 1)}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp teams distribute simd thread_limit(dims(2): 4) // expected-error {{unexpected number of expressions in 'thread_limit' clause (expected 2, have 1)}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp teams distribute parallel for simd thread_limit(dims(2): 4) // expected-error {{unexpected number of expressions in 'thread_limit' clause (expected 2, have 1)}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp teams distribute parallel for thread_limit(dims(2): 4) // expected-error {{unexpected number of expressions in 'thread_limit' clause (expected 2, have 1)}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp teams loop thread_limit(dims(2): 4) // expected-error {{unexpected number of expressions in 'thread_limit' clause (expected 2, have 1)}}
  for (int i = 0; i < 10; ++i) {}
}

void icv_dims(int C) {
  // 7. Dimensionality of num_threads must not exceed the thread-limit-var ICV.

  // Combined constructs, with the clauses in either order.
#pragma omp target parallel thread_limit(dims(2): 4, 4) num_threads(dims(2): 2, 2)
  foo();

#pragma omp target parallel num_threads(dims(2): 2, 2) thread_limit(dims(2): 4, 4)
  foo();

#pragma omp target parallel thread_limit(dims(3): 4, 4, 4) num_threads(dims(2): 2, 2)
  foo();

#pragma omp target parallel num_threads(dims(2): 2, 2) thread_limit(dims(3): 4, 4, 4)
  foo();

#pragma omp target parallel thread_limit(dims(2): 4, 4) num_threads(dims(3): 2, 2, 2)
  // expected-error@-1 {{'dims' modifier in 'num_threads' clause specifies 3 dimensions, but the thread-limit-var ICV has 2 dimensions}}
  // expected-note@-2 {{thread-limit-var ICV is set by this 'thread_limit' clause}}
  foo();

#pragma omp target parallel num_threads(dims(3): 2, 2, 2) thread_limit(dims(2): 4, 4)
  // expected-error@-1 {{'dims' modifier in 'num_threads' clause specifies 3 dimensions, but the thread-limit-var ICV has 2 dimensions}}
  // expected-note@-2 {{thread-limit-var ICV is set by this 'thread_limit' clause}}
  foo();

#pragma omp target parallel num_threads(dims(1): 2)
  foo();

#pragma omp target parallel num_threads(dims(2): 2, 2)
  // expected-error@-1 {{'dims' modifier in 'num_threads' clause specifies 2 dimensions, but the thread-limit-var ICV has 1 dimension}}
  // expected-note@-2 {{thread-limit-var ICV defaults to 1 dimension for this 'target parallel' construct}}
  foo();

#pragma omp target teams distribute parallel for thread_limit(4) num_threads(dims(2): 2, 2)
  // expected-error@-1 {{'dims' modifier in 'num_threads' clause specifies 2 dimensions, but the thread-limit-var ICV has 1 dimension}}
  // expected-note@-2 {{thread-limit-var ICV is set by this 'thread_limit' clause}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp target teams distribute parallel for thread_limit(dims(1): 4) num_threads(dims(2): 2, 2)
  // expected-error@-1 {{'dims' modifier in 'num_threads' clause specifies 2 dimensions, but the thread-limit-var ICV has 1 dimension}}
  // expected-note@-2 {{thread-limit-var ICV is set by this 'thread_limit' clause}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp target teams distribute parallel for num_threads(dims(2): 2, 2) thread_limit(dims(1): 4)
  // expected-error@-1 {{'dims' modifier in 'num_threads' clause specifies 2 dimensions, but the thread-limit-var ICV has 1 dimension}}
  // expected-note@-2 {{thread-limit-var ICV is set by this 'thread_limit' clause}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp target teams distribute parallel for num_threads(dims(2): 2, 2)
  // expected-error@-1 {{'dims' modifier in 'num_threads' clause specifies 2 dimensions, but the thread-limit-var ICV has 1 dimension}}
  // expected-note@-2 {{thread-limit-var ICV defaults to 1 dimension for this 'target teams distribute parallel for' construct}}
  for (int i = 0; i < 10; ++i) {}

  // Nested constructs.
#pragma omp target thread_limit(dims(2): 4, 4)
#pragma omp parallel num_threads(dims(2): 2, 2)
  foo();

#pragma omp target // expected-note {{thread-limit-var ICV defaults to 1 dimension for this 'target' construct}}
#pragma omp parallel num_threads(dims(2): 2, 2) // expected-error {{'dims' modifier in 'num_threads' clause specifies 2 dimensions, but the thread-limit-var ICV has 1 dimension}}
  foo();

#pragma omp target teams thread_limit(dims(2): 4, 4) // expected-note {{thread-limit-var ICV is set by this 'thread_limit' clause}}
#pragma omp parallel num_threads(dims(3): 2, 2, 2) // expected-error {{'dims' modifier in 'num_threads' clause specifies 3 dimensions, but the thread-limit-var ICV has 2 dimensions}}
  foo();

#pragma omp target teams thread_limit(dims(2): 4, 4) // expected-note {{thread-limit-var ICV is set by this 'thread_limit' clause}}
#pragma omp distribute parallel for num_threads(dims(3): 2, 2, 2) // expected-error {{'dims' modifier in 'num_threads' clause specifies 3 dimensions, but the thread-limit-var ICV has 2 dimensions}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp target thread_limit(dims(2): 4, 4)
#pragma omp teams
#pragma omp parallel num_threads(dims(2): 2, 2)
  foo();

#pragma omp target // expected-note {{thread-limit-var ICV defaults to 1 dimension for this 'target' construct}}
#pragma omp teams
#pragma omp parallel num_threads(dims(2): 2, 2) // expected-error {{'dims' modifier in 'num_threads' clause specifies 2 dimensions, but the thread-limit-var ICV has 1 dimension}}
  foo();

  // The thread_limit of the nested teams construct takes precedence.
#pragma omp target thread_limit(dims(3): 4, 4, 4)
#pragma omp teams thread_limit(dims(1): 4) // expected-note {{thread-limit-var ICV is set by this 'thread_limit' clause}}
#pragma omp parallel num_threads(dims(2): 2, 2) // expected-error {{'dims' modifier in 'num_threads' clause specifies 2 dimensions, but the thread-limit-var ICV has 1 dimension}}
  foo();

#pragma omp target thread_limit(4)
#pragma omp teams thread_limit(dims(2): 4, 4)
#pragma omp parallel num_threads(dims(2): 2, 2)
  foo();

  // Combined teams and parallel construct nested in target.
#pragma omp target // expected-note {{thread-limit-var ICV defaults to 1 dimension for this 'target' construct}}
#pragma omp teams distribute parallel for num_threads(dims(2): 2, 2) // expected-error {{'dims' modifier in 'num_threads' clause specifies 2 dimensions, but the thread-limit-var ICV has 1 dimension}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp target
#pragma omp teams distribute parallel for thread_limit(dims(2): 4, 4) num_threads(dims(2): 2, 2)
  for (int i = 0; i < 10; ++i) {}

#pragma omp target teams // expected-note {{thread-limit-var ICV defaults to 1 dimension for this 'target teams' construct}}
#pragma omp parallel num_threads(dims(2): 2, 2) // expected-error {{'dims' modifier in 'num_threads' clause specifies 2 dimensions, but the thread-limit-var ICV has 1 dimension}}
  foo();

  // Constructs combined with simd.
#pragma omp target parallel for simd thread_limit(dims(2): 4, 4) num_threads(dims(2): 2, 2)
  for (int i = 0; i < 10; ++i) {}

#pragma omp target parallel for simd num_threads(dims(2): 2, 2)
  // expected-error@-1 {{'dims' modifier in 'num_threads' clause specifies 2 dimensions, but the thread-limit-var ICV has 1 dimension}}
  // expected-note@-2 {{thread-limit-var ICV defaults to 1 dimension for this 'target parallel for simd' construct}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp target teams distribute parallel for simd thread_limit(dims(2): 4, 4) num_threads(dims(3): 2, 2, 2)
  // expected-error@-1 {{'dims' modifier in 'num_threads' clause specifies 3 dimensions, but the thread-limit-var ICV has 2 dimensions}}
  // expected-note@-2 {{thread-limit-var ICV is set by this 'thread_limit' clause}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp target // expected-note {{thread-limit-var ICV defaults to 1 dimension for this 'target' construct}}
#pragma omp parallel for simd num_threads(dims(2): 2, 2) // expected-error {{'dims' modifier in 'num_threads' clause specifies 2 dimensions, but the thread-limit-var ICV has 1 dimension}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp target thread_limit(dims(2): 4, 4) // expected-note {{thread-limit-var ICV is set by this 'thread_limit' clause}}
#pragma omp teams distribute parallel for simd num_threads(dims(3): 2, 2, 2) // expected-error {{'dims' modifier in 'num_threads' clause specifies 3 dimensions, but the thread-limit-var ICV has 2 dimensions}}
  for (int i = 0; i < 10; ++i) {}

  // Constructs combined with loop.
#pragma omp target parallel loop thread_limit(dims(2): 4, 4) num_threads(dims(2): 2, 2)
  for (int i = 0; i < 10; ++i) {}

#pragma omp target parallel loop num_threads(dims(2): 2, 2)
  // expected-error@-1 {{'dims' modifier in 'num_threads' clause specifies 2 dimensions, but the thread-limit-var ICV has 1 dimension}}
  // expected-note@-2 {{thread-limit-var ICV defaults to 1 dimension for this 'target parallel loop' construct}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp target parallel loop num_threads(dims(3): 2, 2, 2) thread_limit(dims(2): 4, 4)
  // expected-error@-1 {{'dims' modifier in 'num_threads' clause specifies 3 dimensions, but the thread-limit-var ICV has 2 dimensions}}
  // expected-note@-2 {{thread-limit-var ICV is set by this 'thread_limit' clause}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp target thread_limit(dims(2): 4, 4)
#pragma omp parallel loop num_threads(dims(2): 2, 2)
  for (int i = 0; i < 10; ++i) {}

#pragma omp target // expected-note {{thread-limit-var ICV defaults to 1 dimension for this 'target' construct}}
#pragma omp parallel loop num_threads(dims(2): 2, 2) // expected-error {{'dims' modifier in 'num_threads' clause specifies 2 dimensions, but the thread-limit-var ICV has 1 dimension}}
  for (int i = 0; i < 10; ++i) {}

#pragma omp target teams thread_limit(dims(2): 4, 4) // expected-note {{thread-limit-var ICV is set by this 'thread_limit' clause}}
#pragma omp parallel loop num_threads(dims(3): 2, 2, 2) // expected-error {{'dims' modifier in 'num_threads' clause specifies 3 dimensions, but the thread-limit-var ICV has 2 dimensions}}
  for (int i = 0; i < 10; ++i) {}

  // Unused declarations do not count as separate statements.
#pragma omp target // expected-note {{thread-limit-var ICV defaults to 1 dimension for this 'target' construct}}
  {
    int Unused;
#pragma omp parallel num_threads(dims(2): 2, 2) // expected-error {{'dims' modifier in 'num_threads' clause specifies 2 dimensions, but the thread-limit-var ICV has 1 dimension}}
    foo();
  }

  // One-dimensional num_threads is always valid.
#pragma omp target
#pragma omp parallel num_threads(dims(1): 2)
  foo();

#pragma omp target
#pragma omp teams
#pragma omp parallel num_threads(dims(1): 2)
  foo();

#pragma omp target
#pragma omp parallel num_threads(2)
  foo();

#pragma omp target
#pragma omp teams
#pragma omp parallel num_threads(2)
  foo();

  // Parallel regions that are not the single child are not checked.
#pragma omp target teams
  {
    if (C) {
#pragma omp parallel num_threads(dims(3): 10, 10, 10)
      foo();
    }
  }

#pragma omp target
  {
    foo();
#pragma omp parallel num_threads(dims(2): 2, 2)
    foo();
  }

#pragma omp target teams
#pragma omp distribute
  for (int i = 0; i < 10; ++i) {
#pragma omp parallel num_threads(dims(2): 2, 2)
    foo();
  }

#pragma omp target
  {
    int Used = 0;
#pragma omp parallel num_threads(dims(2): 2, 2)
    Used++;
  }

#pragma omp target thread_limit(dims(1): 4)
  {
    auto L = [] {
#pragma omp parallel num_threads(dims(2): 2, 2)
      foo();
    };
    (void)L;
  }

  // Orphaned parallel regions are not checked.
#pragma omp parallel num_threads(dims(3): 2, 2, 2)
  foo();
}

void orphaned_parallel() {
#pragma omp parallel num_threads(dims(3): 2, 2, 2)
  foo();
}

template <int D>
void template_icv_dims() {
#pragma omp target thread_limit(dims(2): 4, 4) // expected-note {{thread-limit-var ICV is set by this 'thread_limit' clause}}
#pragma omp parallel num_threads(dims(D): 1, 1, 1) // expected-error {{'dims' modifier in 'num_threads' clause specifies 3 dimensions, but the thread-limit-var ICV has 2 dimensions}}
  foo();
}

void call_template_icv_dims() {
  template_icv_dims<3>(); // expected-note {{in instantiation of function template specialization 'template_icv_dims<3>' requested here}}
}

template <int D>
void template_test() {
  // 8. Mismatching number of expressions with template arguments.

#pragma omp target teams num_teams(dims(D): 4)
  // expected-error@-1 {{unexpected number of expressions in 'num_teams' clause}}
  // expected-error@-2 {{argument to 'num_teams' clause must be a strictly positive integer value}}
  foo();

#pragma omp target thread_limit(dims(D): 4, 5)
  // expected-error@-1 {{unexpected number of expressions in 'thread_limit' clause}}
  // expected-error@-2 {{argument to 'thread_limit' clause must be a strictly positive integer value}}
  foo();

#pragma omp parallel num_threads(dims(D): 4)
  // expected-error@-1 {{unexpected number of expressions in 'num_threads' clause}}
  // expected-error@-2 {{argument to 'num_threads' clause must be a strictly positive integer value}}
  foo();

#pragma omp target teams distribute num_teams(dims(D): 4, 5)
  // expected-error@-1 {{unexpected number of expressions in 'num_teams' clause}}
  // expected-error@-2 {{argument to 'num_teams' clause must be a strictly positive integer value}}
  for (int i = 0; i < 10; ++i) {}
}

void call_templates() {
  template_test<3>(); // expected-note {{in instantiation of function template specialization 'template_test<3>' requested here}}
  template_test<0>(); // expected-note {{in instantiation of function template specialization 'template_test<0>' requested here}}
}
#endif

#ifdef VERSION52
void version() {
  // 9. Dims modifier requires OpenMP 6.1.

#pragma omp target teams num_teams(dims(1): 4) // expected-error {{'dims' modifier in 'num_teams' clause requires OpenMP 6.1 or later}}
  foo();

#pragma omp target thread_limit(dims(1): 4) // expected-error {{'dims' modifier in 'thread_limit' clause requires OpenMP 6.1 or later}}
  foo();

#pragma omp target parallel num_threads(dims(1): 4) // expected-error {{'dims' modifier in 'num_threads' clause requires OpenMP 6.1 or later}}
  foo();
}
#endif
