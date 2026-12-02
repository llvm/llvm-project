// In MSVC mode a lambda has one static invoker per calling convention. They
// must stay separate functions when the AST is read back from a precompiled
// header (in C++20 the AST reader merges declarations of the same entity).

// RUN: %clang_cc1 -triple i686-pc-windows-msvc -fms-extensions \
// RUN:   -fms-compatibility -std=c++20 -emit-pch -o %t.x86 %s
// RUN: %clang_cc1 -triple i686-pc-windows-msvc -fms-extensions \
// RUN:   -fms-compatibility -std=c++20 -include-pch %t.x86 -emit-llvm -o - %s \
// RUN:   | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-extensions \
// RUN:   -fms-compatibility -std=c++20 -emit-pch -o %t.x64 %s
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-extensions \
// RUN:   -fms-compatibility -std=c++20 -include-pch %t.x64 -emit-llvm -o - %s \
// RUN:   | FileCheck %s

#ifndef HEADER
#define HEADER

template <typename T> struct S {
  static constexpr auto get() { return [](int) {}; }
};
using CFn = void (*)(int);
using VFn = void (__vectorcall *)(int);
inline constexpr CFn CPtr = S<int>::get();
inline constexpr VFn VPtr = S<int>::get();

#else

CFn useC() { return CPtr; }
VFn useV() { return VPtr; }

// CHECK-DAG: define linkonce_odr dso_local void @"?__invoke@{{.*}}@CA{{.*}}"(i32
// CHECK-DAG: define linkonce_odr dso_local x86_vectorcallcc void @"?__invoke@{{.*}}@CQ

#endif
