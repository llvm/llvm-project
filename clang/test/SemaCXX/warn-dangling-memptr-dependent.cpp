// RUN: %clang_cc1 -verify -std=c++20 %s -fsyntax-only
// expected-no-diagnostics

// The member pointer operand of a dependent ".*" is an lvalue in the AST.

template <class T> int &f(T &obj, int T::*pm) {
  int &r = obj.*pm;
  return r;
}
