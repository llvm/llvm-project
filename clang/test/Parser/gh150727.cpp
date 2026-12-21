// RUN: %clang_cc1 -fsyntax-only -verify -std=c++11 %s

template<int> class A
{
  int i;
};

// expected-error@+4 {{expected expression}}
// expected-error@+3 {{expected ')'}}
// expected-error@+2 {{expected function body after function declarator}}
// expected-note@+1 {{to match this '('}}
template<int N> int A<N>::i(decltype(
