// RUN: %clang_cc1 -std=c++20 -fcxx-exceptions -fsyntax-only -verify %s

namespace std {
template <class T> struct numeric_limits; // #decl
}

using E = std::numeric_limits<int>;

auto fail(E e) -> decltype(throw e, void()) { // expected-error 2{{implicit instantiation of undefined template 'std::numeric_limits<int>'}}
  throw e;
}
// expected-note@#decl 2{{template is declared here}}