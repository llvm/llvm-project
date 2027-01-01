// RUN: %clang_cc1 -emit-llvm < %s | FileCheck %s

// CHECK: @.compoundliteral = internal addrspace(1) global i32 1
// CHECK: @x = {{.*}}global ptr addrspace(1) @.compoundliteral

typedef int a __attribute__((address_space(1)));
a* x = &(a){1};

