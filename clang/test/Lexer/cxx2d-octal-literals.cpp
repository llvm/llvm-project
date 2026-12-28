// RUN: %clang_cc1 -fsyntax-only -verify=ext -std=c++98 -pedantic %s
// RUN: %clang_cc1 -fsyntax-only -verify=ext -std=c++26 -pedantic %s
// RUN: %clang_cc1 -fsyntax-only -verify -std=c++2d -pedantic %s
// RUN: %clang_cc1 -fsyntax-only -verify -std=c++26 -pedantic -Wno-c++2d-extensions %s
// RUN: %clang_cc1 -fsyntax-only -verify=compat -std=c++2d -Wpre-c++2d-compat-pedantic %s
// expected-no-diagnostics

int lowercase = 0o17; // ext-warning {{octal integer literals with a '0o' or '0O' prefix are a C++2d extension}} \
                      // compat-warning {{octal integer literals with a '0o' or '0O' prefix are incompatible with C++ standards before C++2d}}
int uppercase = 0O17; // ext-warning {{octal integer literals with a '0o' or '0O' prefix are a C++2d extension}} \
                      // compat-warning {{octal integer literals with a '0o' or '0O' prefix are incompatible with C++ standards before C++2d}}

int zero = 0;
// FIXME: P0085R5 deprecates octal literals without a 0o or 0O prefix, other
// than 0, in C++2d.
int old_style = 017;

#if __cplusplus >= 201103L
constexpr unsigned long long operator""_x(unsigned long long n) { return n; }
static_assert(0o17_x == 15); // ext-warning {{octal integer literals with a '0o' or '0O' prefix are a C++2d extension}} \
                             // compat-warning {{octal integer literals with a '0o' or '0O' prefix are incompatible with C++ standards before C++2d}}
#endif
