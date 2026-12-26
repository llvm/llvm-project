// RUN: %clang_cc1 -fsyntax-only -std=c++23 -Wrange-loop-construct -verify %s

struct ByReference {
  operator int(this const ByReference &);
};

struct ByValue {
  operator int(this ByValue);
};

void test(ByReference (&by_reference)[1], ByValue (&by_value)[1]) {
  for (const int &x : by_reference) {}
  // expected-warning@-1 {{binds to a temporary constructed from type 'ByReference &'}}
  // expected-note@-2 {{use non-reference type 'int'}}

  for (const int &x : by_value) {}
  // expected-warning@-1 {{binds to a temporary constructed from type 'ByValue &'}}
  // expected-note@-2 {{use non-reference type 'int'}}
}
