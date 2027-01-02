// A specialization of a namespace-scope function template that has the same
// signature as an imported hidden friend is a different function: it must
// not become a redeclaration of the friend.
//
// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: %clang_cc1 -std=c++17 -fmodules -fimplicit-module-maps \
// RUN:   -fmodules-cache-path=%t/cache -I%t -fsyntax-only -verify %t/use-a.cpp
// RUN: %clang_cc1 -std=c++17 -fmodules -fimplicit-module-maps \
// RUN:   -fmodules-cache-path=%t/cache -I%t -fsyntax-only -verify %t/use-b.cpp

//--- module.modulemap
module a { header "a.h" export * }
module b { header "b.h" export * }

//--- a.h
template <class T> struct A {
  friend constexpr int operator==(const A &, const A &) { return 1; }
};
template <class T, class U>
constexpr int operator==(const A<T> &, const A<U> &) { return 2; }
inline int instantiate = sizeof(A<int>);

//--- b.h
#include "a.h"
// Deduction instantiates operator==<int, int>, which has the signature of the
// friend of A<int>, imported from a.
inline int fb() { return ::operator==(A<int>{}, A<int>{}); }

//--- use-a.cpp
// expected-no-diagnostics
#include "a.h"
static_assert(::operator==(A<int>{}, A<int>{}) == 2, "");
static_assert(::operator==<int, int>(A<int>{}, A<int>{}) == 2, "");
static_assert((A<int>{} == A<int>{}) == 1, "");

//--- use-b.cpp
// expected-no-diagnostics
#include "b.h"
// Loads the specialization operator==<int, int> from b.
static_assert(::operator==(A<int>{}, A<int>{}) == 2, "");
