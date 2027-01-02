// RUN: %clang_cc1 -triple arm64-apple-macosx -std=c++14 -emit-llvm -o - %s | FileCheck %s

// Constant static data members and variable template specializations, and
// static data members of reference type, are instantiated when first used,
// before the definitions below are available. The definitions are instantiated
// at the end of the translation unit.

int g;

template <class T> struct A {
  static const int c = 1;
  static const int x;
  static int &r;
};
template <class T> extern const int v;

const int *useC() { return &A<int>::c; }
int useX() { return A<int>::x; }
int *useR() { return &A<int>::r; }
int useV() { return v<int>; }

template <class T> const int A<T>::c;
template <class T> const int A<T>::x = 2;
template <class T> int &A<T>::r = g;
template <class T> const int v = 3;

// CHECK-DAG: @_ZN1AIiE1cE = linkonce_odr constant i32 1
// CHECK-DAG: @_ZN1AIiE1xE = linkonce_odr constant i32 2
// CHECK-DAG: @_ZN1AIiE1rE = linkonce_odr constant ptr @g
// CHECK-DAG: @_Z1vIiE = linkonce_odr constant i32 3
