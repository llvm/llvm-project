// RUN: %clang_cc1 -triple arm64-apple-macosx -std=c++14 -emit-llvm -o - %s | FileCheck %s

// A reference to a constant static data member made before its definition is
// instantiated emits the in-class initializer as available_externally. The
// definition instantiated afterwards replaces it.

template <class T> struct A { static const int c = 1; };
const int *beforeA() { return &A<int>::c; }
template <class T> const int A<T>::c;
const int *afterA() { return &A<int>::c; }

template <class T> struct B { static const int c = 2; };
const int *beforeB() { return &B<int>::c; }
template <class T> const int *atEnd() { return &B<T>::c; }
const int *useAtEnd() { return atEnd<int>(); }
template <class T> const int B<T>::c;

// CHECK-DAG: @_ZN1AIiE1cE = linkonce_odr constant i32 1
// CHECK-DAG: @_ZN1BIiE1cE = linkonce_odr constant i32 2
