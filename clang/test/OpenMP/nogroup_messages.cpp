// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=45 -verify=expected,omp-52-and-earlier -ferror-limit 100 -fsyntax-only %s -Wuninitialized
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=51 -verify=expected,omp-52-and-earlier -ferror-limit 100 -fsyntax-only %s -Wuninitialized
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=52 -verify=expected,omp-52-and-earlier -ferror-limit 100 -fsyntax-only %s -Wuninitialized
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=60 -verify=expected,omp-60-and-later   -ferror-limit 100 -fsyntax-only %s -Wuninitialized

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp-simd -fopenmp-version=45 -verify=expected,omp-52-and-earlier -ferror-limit 100 -fsyntax-only %s -Wuninitialized
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp-simd -fopenmp-version=51 -verify=expected,omp-52-and-earlier -ferror-limit 100 -fsyntax-only %s -Wuninitialized
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp-simd -fopenmp-version=52 -verify=expected,omp-52-and-earlier -ferror-limit 100 -fsyntax-only %s -Wuninitialized
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp-simd -fopenmp-version=60 -verify=expected,omp-60-and-later   -ferror-limit 100 -fsyntax-only %s -Wuninitialized

// OpenMP 6.0 adds the optional do_not_synchronize argument to 'nogroup'. It
// need not be a constant. Before 6.0, the argument is ignored with a warning.

void foo() {
}

struct S {
  int x;
};

struct HasBool {
  static bool value;
};

struct HasS {
  static S value;
};

// The argument depends on T, so it is checked when tmain is instantiated.
template <class T> void tmain() {
  #pragma omp taskloop nogroup(T::value) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp taskloop' are ignored}} omp-60-and-later-error {{value of type 'S' is not contextually convertible to 'bool'}}
  for (int i = 0; i < 10; ++i)
    foo();
}

// On a parallel taskloop the argument is captured, but an uninitialized
// variable in it is still diagnosed, as for 'final'. Keep this case above the
// first error in the file: clang skips -Wuninitialized after an error.
void uninit_parallel() {
  int x; // omp-60-and-later-note {{initialize the variable 'x' to silence this warning}}
  #pragma omp parallel master taskloop nogroup(x) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp parallel master taskloop' are ignored}} omp-60-and-later-warning {{variable 'x' is uninitialized when used here}}
  for (int i = 0; i < 10; ++i)
    foo();
}

// On a parallel taskloop, the argument is checked against default(none), as
// for 'final'.
void missing_dsa(int x) {
  #pragma omp parallel master taskloop default(none) nogroup(x) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp parallel master taskloop' are ignored}} omp-60-and-later-error {{variable 'x' must have explicitly specified data sharing attributes}} omp-60-and-later-note {{explicit data sharing attribute requested here}}
  for (int i = 0; i < 10; ++i)
    foo();
}

void shared_dsa(int x) {
  #pragma omp parallel masked taskloop default(none) shared(x) nogroup(x) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp parallel masked taskloop' are ignored}}
  for (int i = 0; i < 10; ++i)
    foo();
}

int main(int argc, char **argv) {
  S s;
  int x = 0;

  #pragma omp taskloop nogroup( // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp taskloop' are ignored}} omp-60-and-later-error {{expected expression}} omp-60-and-later-error {{expected ')'}} omp-60-and-later-note {{to match this '('}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp taskloop nogroup() // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp taskloop' are ignored}} omp-60-and-later-error {{expected expression}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp taskloop nogroup(true) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp taskloop' are ignored}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp taskloop nogroup(0) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp taskloop' are ignored}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp taskloop nogroup(argc) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp taskloop' are ignored}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp taskloop nogroup(3.14) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp taskloop' are ignored}} omp-60-and-later-warning {{implicit conversion from 'double' to 'bool' changes value from 3.14 to true}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp taskloop nogroup(argc > 0 ? argv[1] : argv[2]) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp taskloop' are ignored}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp taskloop nogroup(argv[1] = 2) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp taskloop' are ignored}} omp-60-and-later-error {{expected ')'}} omp-60-and-later-note {{to match this '('}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp taskloop nogroup(s) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp taskloop' are ignored}} omp-60-and-later-error {{value of type 'S' is not contextually convertible to 'bool'}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp taskloop nogroup(S1) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp taskloop' are ignored}} omp-60-and-later-error {{use of undeclared identifier 'S1'}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp taskloop nogroup(1)) // expected-warning {{extra tokens at the end of '#pragma omp taskloop' are ignored}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp taskloop nogroup(1) nogroup // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp taskloop' are ignored}} omp-60-and-later-error {{directive '#pragma omp taskloop' cannot contain more than one 'nogroup' clause}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp taskloop nogroup nogroup(1) // expected-error {{directive '#pragma omp taskloop' cannot contain more than one 'nogroup' clause}} omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp taskloop' are ignored}}
  for (int i = 0; i < 10; ++i)
    foo();
  // OpenMP 6.0 [14.2, taskloop Construct]: nogroup and reduction are an
  // exclusive clause set, so this is an error whatever the argument is.
  #pragma omp taskloop nogroup(false) reduction(+ : x) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp taskloop' are ignored}} omp-60-and-later-error {{'reduction' clause cannot be used with 'nogroup' clause}}
  for (int i = 0; i < 10; ++i)
    x += i;

  #pragma omp taskloop simd nogroup(argc) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp taskloop simd' are ignored}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp master taskloop nogroup(argc) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp master taskloop' are ignored}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp master taskloop simd nogroup(argc) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp master taskloop simd' are ignored}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp parallel master taskloop nogroup(argc) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp parallel master taskloop' are ignored}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp parallel master taskloop simd nogroup(argc) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp parallel master taskloop simd' are ignored}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp masked taskloop nogroup(argc) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp masked taskloop' are ignored}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp masked taskloop simd nogroup(argc) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp masked taskloop simd' are ignored}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp parallel masked taskloop nogroup(argc) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp parallel masked taskloop' are ignored}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp parallel masked taskloop simd nogroup(argc) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp parallel masked taskloop simd' are ignored}}
  for (int i = 0; i < 10; ++i)
    foo();

  tmain<HasS>(); // omp-60-and-later-note {{in instantiation of function template specialization 'tmain<HasS>' requested here}}
  tmain<HasBool>();
  return 0;
}
