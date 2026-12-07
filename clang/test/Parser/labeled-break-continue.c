// RUN: %clang_cc1 -fsyntax-only -verify -std=c2y %s
// RUN: %clang_cc1 -fsyntax-only -verify -fnamed-loops -std=c23 %s
// RUN: %clang_cc1 -fsyntax-only -verify -fnamed-loops -x c++ %s
// RUN: %clang_cc1 -fsyntax-only -verify -x c++ -std=c++2d %s
// RUN: %clang_cc1 -fsyntax-only -verify=disabled-c -std=c23 %s
// RUN: %clang_cc1 -fsyntax-only -verify=disabled-cxx -x c++ %s
// RUN: %clang_cc1 -fsyntax-only -verify=disabled-c -std=c23 -pedantic %s
// RUN: %clang_cc1 -fsyntax-only -verify=disabled-cxx -x c++ -pedantic %s
// expected-no-diagnostics

void f() {
  x1: while (1) break x1; // disabled-c-error {{named 'break' is only supported in C2y}} \
                          // disabled-cxx-error {{named 'break' is only supported in C++29}}
  x2: while (1) continue x2; // disabled-c-error {{named 'continue' is only supported in C2y}} \
                             // disabled-cxx-error {{named 'continue' is only supported in C++29}}
}
