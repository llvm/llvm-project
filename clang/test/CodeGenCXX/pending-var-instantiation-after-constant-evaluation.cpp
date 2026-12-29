// RUN: %clang_cc1 -triple arm64-apple-macosx -std=c++20 -emit-llvm -o - %s | FileCheck %s

template <class T> struct A { static int x; };
template <class T> extern int v;

template <class T> constexpr int g(bool b);
constexpr int h(bool b) { return g<int>(b); }
template <class T> constexpr int g(bool b) { return b ? 1 : A<T>::x + v<T>; }

// Evaluating h(true) instantiates g<int> before A<int>::x and v<int> are
// defined.
static_assert(h(true) == 1);

template <class T> int A<T>::x = 42;
template <class T> int v = 43;

int use() { return h(false); }

// CHECK-DAG: @_ZN1AIiE1xE = linkonce_odr global i32 42
// CHECK-DAG: @_Z1vIiE = linkonce_odr global i32 43
