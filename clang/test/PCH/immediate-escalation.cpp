// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: %clang_cc1 -std=c++23 -x c++-header -emit-pch %t/header.h -o %t/header.pch
// RUN: %clang_cc1 -std=c++23 -include-pch %t/header.pch -verify %t/main.cpp

//--- header.h
consteval int id(int x) { return x; }
template <class T> constexpr int esc(T x) { return id(x); }
int inst = esc(1);

struct S {
  template <class T> constexpr int esc(T x) const { return id(x); }
};
int inst2 = S{}.esc(1);

//--- main.cpp
int use(int x) { // expected-note {{declared here}}
  return esc(x); // expected-error {{call to immediate function 'esc<int>' is not a constant expression}} \
                 // expected-note@header.h:2 {{'esc<int>' is an immediate function because its body contains a call to a consteval function 'id' and that call is not a constant expression}} \
                 // expected-note {{function parameter 'x' with unknown value cannot be used in a constant expression}}
}

int use2(S s, int x) { // expected-note {{declared here}}
  return s.esc(x); // expected-error {{call to immediate function 'S::esc<int>' is not a constant expression}} \
                   // expected-note@header.h:6 {{'esc<int>' is an immediate function because its body contains a call to a consteval function 'id' and that call is not a constant expression}} \
                   // expected-note {{function parameter 'x' with unknown value cannot be used in a constant expression}}
}
