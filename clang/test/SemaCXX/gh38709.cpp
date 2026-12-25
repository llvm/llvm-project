// RUN: %clang_cc1 -triple i386-unknown-linux-gnu -fsyntax-only -std=c++03 -fms-compatibility -verify %s
// RUN: %clang_cc1 -triple i386-unknown-linux-gnu -fsyntax-only -std=c++17 -fms-compatibility -verify %s
// expected-no-diagnostics

// With -fms-compatibility, overload resolution used to depend on whether the
// non-template candidate was declared before or after the template one.
// Both calls must pick the exact-match template and return int.

char *f(float, int);
template <typename T> int f(long, T);
template <typename T> int g(long, T);
char *g(float, int);

bool zip(int x) { return f(x, x) == g(x, x); }
