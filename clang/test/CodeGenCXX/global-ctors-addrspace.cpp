// RUN: %clang_cc1 -triple avr -std=c++17 -emit-llvm -o - %s | FileCheck %s

int f();
inline int x = f();
int use() { return x; }

// CHECK: @llvm.global_ctors = appending global [1 x { i32, ptr addrspace(1), ptr }]
// CHECK-SAME: [{ i32, ptr addrspace(1), ptr } { i32 65535, ptr addrspace(1) @__cxx_global_var_init, ptr @x }]

