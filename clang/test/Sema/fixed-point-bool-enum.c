// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c23 -ffixed-point -fsyntax-only -verify %s
// expected-no-diagnostics

// Conversion to an enumeration with an underlying type of bool has the
// semantics of conversion to bool (C23 6.7.3.3p16).
enum E : bool { F, T };
constexpr enum E a = (enum E)0.5k;
static_assert(a == T);
static_assert((enum E)-0.25r == T);
static_assert((enum E)0.0k == F);
