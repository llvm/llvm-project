// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fvisibility=hidden \
// RUN:   -fmodules -fimplicit-module-maps -fmodules-cache-path=%t/cache \
// RUN:   -emit-llvm %t/test.cpp -o - | FileCheck %s

//--- module.modulemap
module M { header "m.h" }

//--- m.h
void f();
void g();
int var;
namespace N { void h() {} }
struct Default { virtual void f(); };
struct TypeDefault { virtual void f(); };
struct TypeHidden { virtual void f(); };
template <class T> struct Spec;
template <> struct __attribute__((visibility("default"))) Spec<int>;
template <> struct Spec<int> { virtual void f(); };

//--- test.cpp
__attribute__((visibility("default"))) void f();
__attribute__((visibility("default"))) extern int var;
namespace N __attribute__((visibility("default"))) {}
struct __attribute__((visibility("default"))) Default;
struct __attribute__((type_visibility("default"))) TypeDefault;
struct __attribute__((visibility("default"), type_visibility("hidden")))
TypeHidden;

#include "m.h"

__attribute__((visibility("default"))) void g();
void f() {}
void g() {}
void Default::f() {}
void TypeDefault::f() {}
void TypeHidden::f() {}
void Spec<int>::f() {}

// CHECK: @var = global i32
// Symbol and type visibility are inherited independently.
// CHECK-DAG: @_ZTV7Default = constant
// CHECK-DAG: @_ZTI7Default = constant
// CHECK-DAG: @_ZTV11TypeDefault = constant
// CHECK-DAG: @_ZTI11TypeDefault = constant
// CHECK-DAG: @_ZTV10TypeHidden = hidden constant
// CHECK-DAG: @_ZTI10TypeHidden = hidden constant
// Explicit class template specializations do not inherit visibility across
// redeclarations (matching Sema).
// CHECK-DAG: @_ZTV4SpecIiE = hidden constant
// A reopened namespace does not inherit visibility.
// CHECK: define hidden void @_ZN1N1hEv()
// Both functions inherit visibility regardless of the import order.
// CHECK: define dso_local void @_Z1fv()
// CHECK: define dso_local void @_Z1gv()
// CHECK: define dso_local void @_ZN7Default1fEv(
// CHECK: define hidden void @_ZN11TypeDefault1fEv(
// CHECK: define dso_local void @_ZN10TypeHidden1fEv(
// CHECK: define hidden void @_ZN4SpecIiE1fEv(
