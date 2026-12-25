// RUN: %clang_cc1 %s -std=c++26 -freflection -fsyntax-only -verify
// expected-no-diagnostics

[:^^int:] a = 1;
[:^^int:] b = 2;

auto c = true ? a : b;
static_assert(__is_same(decltype(c), int));

template <class T> T func(T x, T) { return x; }
auto d = func(a, b);
static_assert(__is_same(decltype(d), int));
