// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -verify -fsyntax-only -std=c++23 %s

namespace {
class foo {
  [[clang::oracle_function]] long bar(void *a) { return 0; } // expected-error {{'clang::oracle_function' attribute only applies to non-member functions and static member functions}}
  [[clang::oracle_function]] static long baz(void *a) { return 0; }
};

[[clang::oracle_function]] auto foo2() { // expected-error {{'oracle_function' can only be applied to functions that return a 64-bit integer}}
  return 0;
}

[[clang::oracle_function]] auto foo3() {
  return 0L;
}

void foo4() {
  auto bar1 = [] [[clang::oracle_function]]() { // expected-error {{'clang::oracle_function' attribute only applies to non-member functions and static member functions}}
    return 0L;
  };
  auto bar2 = [] [[clang::oracle_function]]() static {
    return 0L;
  };
}

template <typename T> [[clang::oracle_function]] T foo5() { return 0; } // expected-error {{'oracle_function' can only be applied to functions that return a 64-bit integer}}

template long foo5<long>();
template int foo5<int>(); // expected-note {{in instantiation of function template specialization '(anonymous namespace)::foo5<int>' requested here}}
}
