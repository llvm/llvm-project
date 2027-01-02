// RUN: %clang_cc1 -std=c++17 -fsyntax-only -verify %s

constexpr int a = 1, b = 2;
static_assert(__builtin_choose_expr(true, a, b) == 1);
static_assert(__builtin_choose_expr(false, a, b) == 2);

constexpr int i = 0;
constexpr double d = 1.5;
static_assert(__builtin_choose_expr(false, i, d) == 1.5);

namespace GH239057 {
template <typename T, typename U> struct S {
  static constexpr T t = 0;
  static constexpr U u = __builtin_choose_expr(__is_same(T, U), t, u);        // expected-error {{constexpr variable 'u' must be initialized by a constant expression}} \
                                                                              // expected-note {{read of object outside its lifetime is not allowed in a constant expression}} \
                                                                              // expected-note {{declared here}}
};

template struct S<int, double>; // expected-note {{in instantiation of static data member}}
} // namespace GH239057
