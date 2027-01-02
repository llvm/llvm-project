// RUN: %clang_cc1 -fsyntax-only -std=c++17 -verify %s

// Evaluating foo() instantiates wibble<Incomplete>, and with it
// Foo<Incomplete>::bar, before the end of the translation unit.

struct Incomplete; // expected-note {{forward declaration of 'Incomplete'}}
template <class T> struct Foo { static int bar[]; };
template <class T> int Foo<T>::bar[sizeof(T)]; // expected-error {{invalid application of 'sizeof' to an incomplete type 'Incomplete'}}
template <class T> constexpr bool wibble();
constexpr bool foo() {
  return wibble<Incomplete>(); // expected-note {{in instantiation of function template specialization 'wibble<Incomplete>' requested here}}
}
template <class T> constexpr bool wibble() {
  return true || Foo<T>::bar[0]; // expected-note {{in instantiation of static data member 'Foo<Incomplete>::bar' requested here}}
}
static_assert(foo());
