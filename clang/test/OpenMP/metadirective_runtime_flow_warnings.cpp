// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=52 -std=c++11 \
// RUN:   -fopenmp-metadirective-runtime-selection -Wuninitialized \
// RUN:   -Wunreachable-code -fsyntax-only %s

[[noreturn]] void stop();
void use(int);

void plain_parallel() {
  int x; // expected-note {{initialize the variable 'x' to silence this warning}}
#pragma omp parallel
  {
    use(x); // expected-warning {{variable 'x' is uninitialized when used here}}
  }
}

void runtime_metadirective(int flag) {
  int x; // expected-note {{initialize the variable 'x' to silence this warning}}
#pragma omp metadirective when(user={condition(flag)}: parallel) otherwise(single)
  {
    use(x); // expected-warning {{variable 'x' is uninitialized when used here}}
  }
}

void unreachable_parallel() {
#pragma omp parallel
  {
    stop();
    use(1); // expected-warning {{code will never be executed}}
  }
}

// Each variant has its own copy of the statement, so this warns twice.
void unreachable_metadirective(int flag) {
#pragma omp metadirective when(user={condition(flag)}: parallel) otherwise(single)
  {
    stop();
    use(1); // expected-warning 2 {{code will never be executed}}
  }
}
