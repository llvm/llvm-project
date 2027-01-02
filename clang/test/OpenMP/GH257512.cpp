// RUN: %clang_cc1 -fsyntax-only -verify -fopenmp %s
// RUN: %clang_cc1 -fsyntax-only -verify -fopenmp \
// RUN:   -triple x86_64-unknown-linux-gnu -fopenmp-targets=nvptx64 %s
// RUN: %clang_cc1 -fsyntax-only -verify -fopenmp -triple nvptx64 \
// RUN:   -fopenmp-is-target-device %s

// A class with an invalid destructor used to crash clang with -fopenmp when a
// temporary of that class was created or an object of that class was deleted.

template <typename T> struct S {};

template <> struct S<int> {
  ~S() = foo(); // expected-error {{use of undeclared identifier 'foo'}}
  // expected-error@-1 {{does not look like a pure-specifier}}
};

auto bar() {
  return S<int>{};
}

void del(S<int> *p, S<int> *q) {
  delete p;
  delete[] q;
}

#pragma omp declare target
S<int> dev_bar() { return S<int>{}; }
void dev_del(S<int> *p) { delete p; }
#pragma omp end declare target
