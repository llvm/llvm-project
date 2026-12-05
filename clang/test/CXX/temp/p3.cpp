// RUN: %clang_cc1 -verify %s

template<typename T> struct S {
  static int a, b;
};

template<typename T> int S<T>::a, S<T>::b; // expected-error {{can only declare a single entity}}

template<typename T> struct A { static A a; } A<T>::a; // expected-error {{expected ';' after struct}} \
                                                          expected-error {{use of undeclared identifier 'T'}}

template<typename T> struct B { } f(); // expected-error {{expected ';' after struct}} \
                                          expected-error {{a type specifier is required}}

template<typename T> struct C { } // expected-error {{expected ';' after struct}}

A<int> c;

namespace GH82499 {
template <int>
constexpr struct {} test; // expected-error {{cannot be defined in the type of a variable template}}

template <int> struct {} *pointer; // expected-error {{cannot be defined in the type of a variable template}}

template <int> struct {} array[3]; // expected-error {{cannot be defined in the type of a variable template}}

template <int>
struct {} const qualified{}; // expected-error {{cannot be defined in the type of a variable template}}

using Next = int;
template <int> struct MissingSemi {} // expected-error {{expected ';' after struct}}
Next next;

template <int> struct {}; // expected-error {{cannot declare a class template with no name}}
}

struct D {
  template<typename T> static const int x = 0, f(); // expected-error {{can only declare a single entity}}

  template<typename T> static const int g(), y = 0; // expected-error {{can only declare a single entity}}
};
