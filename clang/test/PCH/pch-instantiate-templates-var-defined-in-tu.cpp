// Variables and functions that header code uses, but whose definitions only
// appear in the translation unit, are instantiated there.

// RUN: %clang_cc1 -triple arm64-apple-macosx -std=c++14 -emit-pch -o %t.plain.pch %s
// RUN: %clang_cc1 -triple arm64-apple-macosx -std=c++14 -include-pch %t.plain.pch -emit-llvm -o - %s -DBODY | FileCheck %s

// The definitions are still missing when the PCH is built, which is not
// diagnosed there.
// RUN: %clang_cc1 -triple arm64-apple-macosx -std=c++14 -emit-pch -fpch-instantiate-templates -Wundefined-var-template -Wundefined-func-template -verify -o %t.inst.pch %s
// RUN: %clang_cc1 -triple arm64-apple-macosx -std=c++14 -include-pch %t.inst.pch -emit-llvm -o - %s -DBODY | FileCheck %s

// RUN: %clang_cc1 -triple arm64-apple-macosx -std=c++14 -include-pch %t.inst.pch -fsyntax-only -Wundefined-var-template -Wundefined-func-template %s 2>&1 | FileCheck --check-prefix=NODEFS %s

#ifndef HEADER_H
#define HEADER_H

// expected-no-diagnostics

template <class T> struct A { static int x; static int f(); };
struct B { template <class T> static int m; };
template <class T> extern int v;
template <class T> extern int v<T *>;

inline int useAll() {
  return A<int>::x + A<int>::f() + B::m<int> + v<int> + v<int *>;
}

#elif defined(BODY)

template <class T> int A<T>::x = 1;
template <class T> int A<T>::f() { return 5; }
template <class T> int B::m = 2;
template <class T> int v = 3;
template <class T> int v<T *> = 4;
int use() { return useAll(); }

#else

int use() { return useAll(); }

#endif

// CHECK-DAG: @_ZN1AIiE1xE = linkonce_odr global i32 1
// CHECK-DAG: @_ZN1B1mIiEE = linkonce_odr global i32 2
// CHECK-DAG: @_Z1vIiE = linkonce_odr global i32 3
// CHECK-DAG: @_Z1vIPiE = linkonce_odr global i32 4
// CHECK-DAG: define linkonce_odr noundef i32 @_ZN1AIiE1fEv()

// NODEFS-DAG: warning: instantiation of variable 'A<int>::x' required here, but no definition is available
// NODEFS-DAG: warning: instantiation of function 'A<int>::f' required here, but no definition is available
// NODEFS-DAG: warning: instantiation of variable 'B::m<int>' required here, but no definition is available
// NODEFS-DAG: warning: instantiation of variable 'v<int>' required here, but no definition is available
// NODEFS-DAG: warning: instantiation of variable 'v<int *>' required here, but no definition is available
