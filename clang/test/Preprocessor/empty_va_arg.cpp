// RUN: %clang_cc1 -Eonly -std=c17 -pedantic -verify=c17,expected -x c %s
// RUN: %clang_cc1 -Eonly -std=c23 -pedantic -Wpre-c23-compat -verify=c23,expected -x c %s
// RUN: %clang_cc1 -Eonly -std=c++17 -pedantic -verify=cxx17,expected %s
// RUN: %clang_cc1 -Eonly -std=c++20 -pedantic -Wpre-c++20-compat -verify=cxx20,expected %s

// GH109677: -Wno-gnu-zero-variadic-macro-arguments must silence the C++20 extension warning.
// RUN: %clang_cc1 -Eonly -std=gnu++14 -Wc++20-extensions -verify=cxx17,expected %s
// RUN: %clang_cc1 -Eonly -std=gnu++14 -Wc++20-extensions -Wno-gnu-zero-variadic-macro-arguments -verify=silent %s

// silent-no-diagnostics

#define FOO(x, ...) // expected-note  {{macro 'FOO' defined here}}

int main() {
  FOO(42) // c17-warning {{passing no argument for the '...' parameter of a variadic macro is a C23 extension}} \
          // cxx17-warning {{passing no argument for the '...' parameter of a variadic macro is a C++20 extension}} \
          // c23-warning {{passing no argument for the '...' parameter of a variadic macro is incompatible with C standards before C23}} \
          // cxx20-warning {{passing no argument for the '...' parameter of a variadic macro is incompatible with C++ standards before C++20}}
}

