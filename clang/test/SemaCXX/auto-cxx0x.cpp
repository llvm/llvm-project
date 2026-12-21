// RUN: %clang_cc1 -fsyntax-only -verify %s -std=c++11
// RUN: %clang_cc1 -fsyntax-only -verify %s -std=c++1y
void f() {
  auto int a; // expected-warning {{'auto' storage class specifier is not permitted in C++11, and will not be supported in future releases}}
  int auto b; // expected-error {{cannot combine with previous 'int' declaration specifier}}
}

typedef auto PR25449(); // expected-error {{'auto' not allowed in typedef}}

thread_local auto x; // expected-error {{requires an initializer}}
#ifdef __MVS__
// expected-error@-2 {{thread-local storage is not supported for the current target}}
#endif

void g() {
  [](auto){}(0);
#if __cplusplus == 201103L
  // expected-error@-2 {{'auto' not allowed in lambda parameter before C++14}}
#endif
}

void rdar47689465() {
  int x = 0;
  [](auto __attribute__((noderef)) *){}(&x);
#if __cplusplus == 201103L
  // expected-error@-2 {{'auto' not allowed in lambda parameter before C++14}}
#endif
}

namespace GH22203 {
// Merging the block-scope declaration with 'h' computes the linkage of 'h'
// while its type is still undeduced.
auto h = [] { extern auto h; }; // expected-error {{declaration of variable 'h' with deduced type 'auto' requires an initializer}}
} // namespace GH22203
