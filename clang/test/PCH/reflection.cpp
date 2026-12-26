// Test without PCH
// RUN: %clang_cc1 -std=c++26 -freflection %s -include %S/reflection_include.h -fsyntax-only -verify

// RUN: %clang_cc1 -std=c++26 -freflection -x c++-header %S/reflection_include.h -emit-pch -o %t
// RUN: %clang_cc1 -std=c++26 -freflection -include-pch %t -verify %s

// expected-no-diagnostics

static_assert(^^int == ^^int);
static_assert(^^int != ^^double);
static_assert(info{} != ^^int);
static_assert(__is_same(decltype(^^int), info));
static_assert(__is_same(decltype(^^double), info));

static_assert(__is_same(AliasInt, int));
static_assert(__is_same(AliasDouble, double));
static_assert(__is_same(Alias<^^long>, long));
static_assert(__is_same([:x:], int));
static_assert(__is_same(A<^^unsigned int>::type, unsigned int));
static_assert(__is_same(decltype(y), unsigned int));
static_assert(__is_same(decltype(S<^^char>::m), char));
B b(1);
AliasInt x = 1;
