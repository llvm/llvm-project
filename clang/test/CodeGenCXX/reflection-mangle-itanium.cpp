// RUN: %clang_cc1 -std=c++26 -freflection -triple x86_64-unknown-linux-gnu \
// RUN:   -emit-llvm -o - %s | FileCheck %s
// RUN: %if cir-enabled %{ %clang_cc1 -fclangir -std=c++26 -freflection -triple x86_64-unknown-linux-gnu   -emit-llvm -o - %s | FileCheck %s %}

using info = decltype(^^int);
using Type = int;

template <auto A>
void foo () {}

int main() {
  foo <info {}> ();
  // CHECK: @_Z3fooITnDaLDmnuEEvv
  foo <^^void> ();
  // CHECK: @_Z3fooITnDaLDmtyvEEvv
  foo <^^bool> ();
  // CHECK: @_Z3fooITnDaLDmtybEEvv
  foo <^^char> ();
  // CHECK: @_Z3fooITnDaLDmtycEEvv
  foo <^^signed char> ();
  // CHECK: @_Z3fooITnDaLDmtyaEEvv
  foo <^^unsigned char> ();
  // CHECK: @_Z3fooITnDaLDmtyhEEvv
  foo <^^short> ();
  // CHECK: @_Z3fooITnDaLDmtysEEvv
  foo <^^unsigned short> ();
  // CHECK: @_Z3fooITnDaLDmtytEEvv
  foo <^^int> ();
  // CHECK: @_Z3fooITnDaLDmtyiEEvv
  foo <^^unsigned int> ();
  // CHECK: @_Z3fooITnDaLDmtyjEEvv
  foo <^^long> ();
  // CHECK: @_Z3fooITnDaLDmtylEEvv
  foo <^^unsigned long> ();
  // CHECK: @_Z3fooITnDaLDmtymEEvv
  foo <^^long long> ();
  // CHECK: @_Z3fooITnDaLDmtyxEEvv
  foo <^^unsigned long long> ();
  // CHECK: @_Z3fooITnDaLDmtyyEEvv
  foo <^^float> ();
  // CHECK: @_Z3fooITnDaLDmtyfEEvv
  foo <^^double> ();
  // CHECK: @_Z3fooITnDaLDmtydEEvv
  foo <^^long double> ();
  // CHECK: @_Z3fooITnDaLDmtyeEEvv
  foo <^^__int128> ();
  // CHECK: @_Z3fooITnDaLDmtynEEvv
  foo <^^unsigned __int128> ();
  // CHECK: @_Z3fooITnDaLDmtyoEEvv
  foo <^^Type> ();
  // CHECK: @_Z3fooITnDaLDmta4TypeEEvv
  return 0;
}

int g(info, int);

template <info R> struct S {
  template <class T> static auto h(T t) -> decltype(g(info(), t)) { return 0; }
  template <class T> static auto f(T t) -> decltype(g(R, t)) { return 0; }
};

void substituted() {
  S<^^int>::f(1);
  // CHECK: @_ZN1SILDmtyiEE1fIiEEDTcl1gLDmtyiEfp_EET_
  S<info{}>::f(1);
  // CHECK: @_ZN1SILDmnuEE1fIiEEDTcl1gLDmnuEfp_EET_
  S<info{}>::h(1);
  // CHECK: @_ZN1SILDmnuEE1hIiEEDTcl1gcvDm_Efp_EET_
}
