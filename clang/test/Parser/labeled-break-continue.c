// RUN: %clang_cc1 -fsyntax-only -verify=c23 -Wc2y-extensions -std=c23 %s
// RUN: %clang_cc1 -fsyntax-only -verify -std=c2y %s
// RUN: %clang_cc1 -fsyntax-only -verify=cxx23 -Wc++2d-extensions -x c++ -std=c++23 %s
// RUN: %clang_cc1 -fsyntax-only -verify -x c++ -std=c++2d %s
// expected-no-diagnostics

void f() {
  x1: while (1) break x1; // c23-warning {{named 'break' statement is a C2y extension}} \
                          // cxx23-warning {{named 'break' statement is a C++2d extension}}
  x2: while (1) continue x2; // c23-warning {{named 'continue' statement is a C2y extension}} \
                             // cxx23-warning {{named 'continue' statement is a C++2d extension}}
}
