// RUN: rm -rf %t
// RUN: mkdir -p %t
// RUN: split-file %s %t
//
// RUN: %clang_cc1 -std=c++20 -triple x86_64-linux-gnu %t/a.cppm -emit-module-interface -o %t/a.pcm
// RUN: %clang_cc1 -std=c++20 -triple x86_64-linux-gnu %t/a.cppm -emit-llvm -o - | FileCheck %t/a.cppm
// RUN: %clang_cc1 -std=c++20 -triple x86_64-linux-gnu %t/impl.cpp -fmodule-file=a=%t/a.pcm -emit-llvm -o - | FileCheck %t/impl.cpp

// The linkage of a decltype(auto) variable or a structured binding declaration
// is not known until its type is deduced: a const type gives it internal
// linkage outside a module interface. A lambda in its initializer is then not
// numbered in the context of the variable, and has internal linkage.

//--- a.cppm
export module a;
struct S { int i; };
template <class F> const S make(F f) { f(); return S{1}; }
// In the interface, const does not give internal linkage, so the lambda is
// still numbered in the context of the variable.
export decltype(auto) in_interface = make([] {});
// CHECK-DAG: define linkonce_odr {{.*}}@_ZNKW1a12in_interfaceMUlvE_clEv(
module :private;
decltype(auto) in_private = make([] {});
const S *p = &in_private;
// CHECK-DAG: @_ZL10in_private = internal global
// CHECK-DAG: define internal void @"_ZNK3$_0clEv"(

// The rule only applies to variables at namespace scope that are not extern,
// so these lambdas are still numbered in the context of the variable.
inline int f() {
  static decltype(auto) local = make([] {});
  return local.i;
}
int g() { return f(); }
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZW1a1fvENK5localMUlvE_clEv(
extern decltype(auto) ext = make([] {});
// CHECK-DAG: @_ZW1a3ext = global
// CHECK-DAG: define linkonce_odr {{.*}}@_ZNKW1a3extMUlvE_clEv(

//--- impl.cpp
module a;
struct T { int i; };
template <class F> const T make2(F f) { f(); return T{1}; }
decltype(auto) in_impl = make2([] {});
const T *q = &in_impl;
// CHECK-DAG: @_ZL7in_impl = internal global
// CHECK-DAG: define internal void @"_ZNK3$_0clEv"(
