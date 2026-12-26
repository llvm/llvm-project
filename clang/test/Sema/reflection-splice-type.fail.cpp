// RUN: %clang_cc1 %s -std=c++26 -freflection -fsyntax-only -verify
// RUN: %clang_cc1 %s -std=c++26 -freflection -fexperimental-new-constant-interpreter -fsyntax-only -verify

using info = decltype(^^int);
using Alias = [:info{}:]; // expected-error {{null reflection cannot be spliced as a type}}

template <info R> struct A : [:R:] {}; // expected-error {{base specifier must name a class}}
template <info R> struct B : [:R:]<int> {}; // expected-error {{splice with a template argument list is not yet supported}}

consteval void splice_base_class()
{
  A<^^int> a; // expected-note {{in instantiation of template class}}
}

consteval void f()
{
  constexpr int x = 42;
  constexpr auto y = [:x:]; // expected-error {{converting 'int' to incompatible type 'std::meta::info'}}

  typename [:^^int:] a = "x"; // expected-error {{cannot initialize a variable of type 'typename [: ^^int :]' (aka 'int') with an lvalue of type 'const char[2]'}}
  const typename [:^^int:] *b = "x"; // expected-error {{cannot initialize a variable of type 'const typename [: ^^int :] *' (aka 'const int *') with an lvalue of type 'const char[2]'}}
}
