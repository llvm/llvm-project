// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=60 -verify=expected -ferror-limit 100 -fsyntax-only %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=60 -verify=expected,pedantic -pedantic -ferror-limit 100 -fsyntax-only %s

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp-simd -fopenmp-version=60 -verify=expected -ferror-limit 100 -fsyntax-only %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp-simd -fopenmp-version=60 -verify=expected,pedantic -pedantic -ferror-limit 100 -fsyntax-only %s

// In C, an expression of OpenMP logical type is a scalar expression (OpenMP
// 6.0, section 6.1). So any scalar constant is a valid can_merge argument; it
// is converted to bool. An argument that is not an integer constant expression
// but can be folded to a constant, such as a 'const int' variable, is accepted.

const int GK = 1;
int G;

int main(int argc, char **argv) {
  const int K = 1;
  enum { E = 1 };

  #pragma omp task mergeable(1)
  ;
  #pragma omp task mergeable(E)
  ;
  #pragma omp task mergeable(sizeof(int) > 2)
  ;
  #pragma omp task mergeable(K) // pedantic-warning {{expression is not an integer constant expression; folding it to a constant is a GNU extension}}
  ;
  #pragma omp task mergeable(GK) // pedantic-warning {{expression is not an integer constant expression; folding it to a constant is a GNU extension}}
  ;
  #pragma omp task mergeable(3.14) // expected-warning {{implicit conversion from 'double' to '_Bool' changes value from 3.14 to true}} pedantic-warning {{expression is not an integer constant expression; folding it to a constant is a GNU extension}}
  ;
  #pragma omp task mergeable(0.0) // pedantic-warning {{expression is not an integer constant expression; folding it to a constant is a GNU extension}}
  ;
  #pragma omp task mergeable((void *)0) // pedantic-warning {{expression is not an integer constant expression; folding it to a constant is a GNU extension}}
  ;
  #pragma omp task mergeable(&G) // expected-warning {{address of 'G' will always evaluate to 'true'}} pedantic-warning {{expression is not an integer constant expression; folding it to a constant is a GNU extension}}
  ;
  struct S { int x; } s;
  #pragma omp task mergeable(s) // expected-error {{value of type 'struct S' is not contextually convertible to 'bool'}}
  ;
  #pragma omp task mergeable(argc) // expected-error {{expression is not an integer constant expression}}
  ;
  return 0;
}
