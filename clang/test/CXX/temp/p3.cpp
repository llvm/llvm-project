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

template <int> struct {} // expected-error {{cannot declare a class template with no name}} \
    // expected-error {{expected ';' after struct}}
using AfterMissingSemi = int;
AfterMissingSemi afterMissingSemi;

template <int> struct {} // expected-error {{cannot declare a class template with no name}} \
    // expected-error {{expected ';' after struct}}
Next afterMissingSemiWithTypeName;
int useAfterMissingSemi = afterMissingSemiWithTypeName;

template <int> struct {}; // expected-error {{cannot declare a class template with no name}}

// Decl-specifiers and attributes between the class body and the missing
// declarator must not hide the anonymous class template.
template <int> struct {} const; // expected-error {{cannot declare a class template with no name}}
template <int> struct {} __attribute__((unused)); // expected-error {{cannot declare a class template with no name}}
template <int> struct {} [[deprecated]]; // expected-error {{cannot declare a class template with no name}} \
    // expected-error {{'deprecated' attribute cannot be applied to types}}
template <> struct {}; // expected-error {{cannot declare a class template with no name}}

// A declarator after a decl-specifier still makes this a variable template.
template <int> struct {} const *ptr; // expected-error {{cannot be defined in the type of a variable template}}
template <int> struct {} const constexpr cx{}; // expected-error {{cannot be defined in the type of a variable template}}
template <int> struct {} const static sx{}; // expected-error {{cannot be defined in the type of a variable template}}
template <int> struct {} const inline ix; // expected-error {{cannot be defined in the type of a variable template}}
template <int> struct {} constexpr value{}; // expected-error {{cannot be defined in the type of a variable template}}
template <int> struct {} static member{}; // expected-error {{cannot be defined in the type of a variable template}}
template <int> struct {} inline var; // expected-error {{cannot be defined in the type of a variable template}}
#if __cplusplus >= 202002L
template <int> struct {} constinit ci{}; // expected-error {{cannot be defined in the type of a variable template}}
#endif
}

struct D {
  template<typename T> static const int x = 0, f(); // expected-error {{can only declare a single entity}}

  template<typename T> static const int g(), y = 0; // expected-error {{can only declare a single entity}}
};
