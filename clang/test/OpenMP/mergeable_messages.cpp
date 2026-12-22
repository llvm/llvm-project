// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=45 -verify=expected,omp-52-and-earlier -ferror-limit 100 -fsyntax-only %s -Wuninitialized
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=51 -verify=expected,omp-52-and-earlier -ferror-limit 100 -fsyntax-only %s -Wuninitialized
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=52 -verify=expected,omp-52-and-earlier -ferror-limit 100 -fsyntax-only %s -Wuninitialized
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=60 -verify=expected,omp-60-and-later   -ferror-limit 100 -fsyntax-only %s -Wuninitialized

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp-simd -fopenmp-version=45 -verify=expected,omp-52-and-earlier -ferror-limit 100 -fsyntax-only %s -Wuninitialized
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp-simd -fopenmp-version=51 -verify=expected,omp-52-and-earlier -ferror-limit 100 -fsyntax-only %s -Wuninitialized
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp-simd -fopenmp-version=52 -verify=expected,omp-52-and-earlier -ferror-limit 100 -fsyntax-only %s -Wuninitialized
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp-simd -fopenmp-version=60 -verify=expected,omp-60-and-later   -ferror-limit 100 -fsyntax-only %s -Wuninitialized

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp      -fopenmp-version=60 -std=c++20 -verify=expected,omp-60-and-later -ferror-limit 100 -fsyntax-only %s -Wuninitialized
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp-simd -fopenmp-version=60 -std=c++20 -verify=expected,omp-60-and-later -ferror-limit 100 -fsyntax-only %s -Wuninitialized

// OpenMP 6.0 adds the optional can_merge argument to 'mergeable'. It must be
// a constant expression. Before 6.0, the argument is ignored with a warning.

typedef unsigned long omp_event_handle_t;

void foo() {
}

struct S {
  int x;
};

struct NotConstant {
  static bool value; // #nc-value
};

struct Constant {
  static constexpr bool value = false;
};

// The argument depends on T, so it is checked when tmain is instantiated.
template <class T> void tmain() {
  #pragma omp task mergeable(T::value) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp task' are ignored}} omp-60-and-later-error {{expression is not an integral constant expression}} omp-60-and-later-note {{read of non-const variable 'value' is not allowed in a constant expression}} omp-60-and-later-note@#nc-value {{declared here}}
  foo();
}

#if __cplusplus >= 202002L
// A constant argument is not evaluated at run time, so for -Wuninitialized it
// neither reads nor initializes a variable. Keep these cases above the first
// error in the file: clang skips -Wuninitialized after an error.
constexpr bool mergeable_const_arg(const int &) { return true; }
void mergeable_const_reference() {
  int x;
  #pragma omp task mergeable(mergeable_const_arg(x))
  foo();
}

constexpr bool mergeable_mutable_arg(int &) { return true; }
void consume(int);
void mergeable_mutable_reference() {
  int x; // omp-60-and-later-note {{initialize the variable 'x' to silence this warning}}
  #pragma omp task mergeable(mergeable_mutable_arg(x))
  foo();
  consume(x); // omp-60-and-later-warning {{variable 'x' is uninitialized when used here}}
}

// Converting a class temporary to bool can be a constant expression, and the
// temporary's destructor is part of the constant-expression check. Sema
// finishes the converted argument as a full expression, as for 'final'.
void non_constexpr(); // #non-constexpr

struct Flag {
  bool Call;
  constexpr explicit operator bool() const { return true; }
  constexpr ~Flag() {
    if (Call)
      non_constexpr(); // #dtor-call
  }
};

// Each Flag{true} below gets these two notes from its destructor.
// omp-60-and-later-note@#dtor-call 2 {{non-constexpr function 'non_constexpr' cannot be used in a constant expression}}
// omp-60-and-later-note@#non-constexpr 2 {{declared here}}

void temporary_with_dtor() {
  #pragma omp task mergeable(Flag{false})
  foo();
  #pragma omp parallel masked taskloop mergeable(Flag{false})
  for (int i = 0; i < 4; ++i)
    foo();
  #pragma omp task mergeable(Flag{true}) // omp-60-and-later-error {{expression is not an integral constant expression}} omp-60-and-later-note {{in call to 'Flag{true}.~Flag()'}}
  foo();
}

template <bool Call> void temporary_with_dtor_template() {
  #pragma omp task mergeable(Flag{Call}) // omp-60-and-later-error {{expression is not an integral constant expression}} omp-60-and-later-note {{in call to 'Flag{true}.~Flag()'}}
  foo();
}

void instantiate_temporary_with_dtor() {
  temporary_with_dtor_template<false>();
  temporary_with_dtor_template<true>(); // omp-60-and-later-note {{in instantiation of function template specialization 'temporary_with_dtor_template<true>' requested here}}
}
#endif

int main(int argc, char **argv) { // #main
  // Each non-constant use of argc or argv below also gets this note.
  // omp-60-and-later-note@#main 13 {{declared here}}
  S s;
  omp_event_handle_t evt;
  constexpr int C = 10;
  const int K = 1;

  #pragma omp task mergeable( // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp task' are ignored}} omp-60-and-later-error {{expected expression}} omp-60-and-later-error {{expected ')'}} omp-60-and-later-note {{to match this '('}}
  foo();
  #pragma omp task mergeable() // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp task' are ignored}} omp-60-and-later-error {{expected expression}}
  foo();
  #pragma omp task mergeable(true) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp task' are ignored}}
  foo();
  #pragma omp task mergeable(0) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp task' are ignored}}
  foo();
  #pragma omp task mergeable(C > 5) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp task' are ignored}}
  foo();
  #pragma omp task mergeable(K) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp task' are ignored}}
  foo();
  #pragma omp task mergeable(3.14) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp task' are ignored}} omp-60-and-later-warning {{implicit conversion from 'double' to 'bool' changes value from 3.14 to true}}
  foo();
  #pragma omp task mergeable(argc) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp task' are ignored}} omp-60-and-later-error {{expression is not an integral constant expression}} omp-60-and-later-note {{function parameter 'argc' with unknown value cannot be used in a constant expression}}
  foo();
  #pragma omp task mergeable(argc > 0 ? true : false) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp task' are ignored}} omp-60-and-later-error {{expression is not an integral constant expression}} omp-60-and-later-note {{function parameter 'argc' with unknown value cannot be used in a constant expression}}
  foo();
  #pragma omp task mergeable(argv[1] = 2) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp task' are ignored}} omp-60-and-later-error {{expected ')'}} omp-60-and-later-note {{to match this '('}} omp-60-and-later-error {{expression is not an integral constant expression}} omp-60-and-later-note {{function parameter 'argv' with unknown value cannot be used in a constant expression}}
  foo();
  #pragma omp task mergeable(s) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp task' are ignored}} omp-60-and-later-error {{value of type 'S' is not contextually convertible to 'bool'}}
  foo();
  #pragma omp task mergeable(S1) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp task' are ignored}} omp-60-and-later-error {{use of undeclared identifier 'S1'}}
  foo();
  #pragma omp task mergeable(1)) // expected-warning {{extra tokens at the end of '#pragma omp task' are ignored}}
  foo();
  #pragma omp task mergeable(1) mergeable // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp task' are ignored}} omp-60-and-later-error {{directive '#pragma omp task' cannot contain more than one 'mergeable' clause}}
  foo();
  #pragma omp task mergeable mergeable(1) // expected-error {{directive '#pragma omp task' cannot contain more than one 'mergeable' clause}} omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp task' are ignored}}
  foo();
  #pragma omp task mergeable(false) detach(evt) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp task' are ignored}} omp-60-and-later-error {{'detach' and 'mergeable' clause are mutually exclusive and may not appear on the same directive}} omp-60-and-later-note {{'mergeable' clause is specified here}}
  foo();

  #pragma omp taskloop mergeable(argc) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp taskloop' are ignored}} omp-60-and-later-error {{expression is not an integral constant expression}} omp-60-and-later-note {{function parameter 'argc' with unknown value cannot be used in a constant expression}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp taskloop simd mergeable(argc) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp taskloop simd' are ignored}} omp-60-and-later-error {{expression is not an integral constant expression}} omp-60-and-later-note {{function parameter 'argc' with unknown value cannot be used in a constant expression}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp master taskloop mergeable(argc) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp master taskloop' are ignored}} omp-60-and-later-error {{expression is not an integral constant expression}} omp-60-and-later-note {{function parameter 'argc' with unknown value cannot be used in a constant expression}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp master taskloop simd mergeable(argc) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp master taskloop simd' are ignored}} omp-60-and-later-error {{expression is not an integral constant expression}} omp-60-and-later-note {{function parameter 'argc' with unknown value cannot be used in a constant expression}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp parallel master taskloop mergeable(argc) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp parallel master taskloop' are ignored}} omp-60-and-later-error {{expression is not an integral constant expression}} omp-60-and-later-note {{function parameter 'argc' with unknown value cannot be used in a constant expression}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp parallel master taskloop simd mergeable(argc) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp parallel master taskloop simd' are ignored}} omp-60-and-later-error {{expression is not an integral constant expression}} omp-60-and-later-note {{function parameter 'argc' with unknown value cannot be used in a constant expression}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp masked taskloop mergeable(argc) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp masked taskloop' are ignored}} omp-60-and-later-error {{expression is not an integral constant expression}} omp-60-and-later-note {{function parameter 'argc' with unknown value cannot be used in a constant expression}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp masked taskloop simd mergeable(argc) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp masked taskloop simd' are ignored}} omp-60-and-later-error {{expression is not an integral constant expression}} omp-60-and-later-note {{function parameter 'argc' with unknown value cannot be used in a constant expression}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp parallel masked taskloop mergeable(argc) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp parallel masked taskloop' are ignored}} omp-60-and-later-error {{expression is not an integral constant expression}} omp-60-and-later-note {{function parameter 'argc' with unknown value cannot be used in a constant expression}}
  for (int i = 0; i < 10; ++i)
    foo();
  #pragma omp parallel masked taskloop simd mergeable(argc) // omp-52-and-earlier-warning {{extra tokens at the end of '#pragma omp parallel masked taskloop simd' are ignored}} omp-60-and-later-error {{expression is not an integral constant expression}} omp-60-and-later-note {{function parameter 'argc' with unknown value cannot be used in a constant expression}}
  for (int i = 0; i < 10; ++i)
    foo();

  tmain<NotConstant>(); // omp-60-and-later-note {{in instantiation of function template specialization 'tmain<NotConstant>' requested here}}
  tmain<Constant>();
  return 0;
}
