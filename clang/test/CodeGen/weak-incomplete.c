// RUN: %clang_cc1 -emit-llvm < %s | FileCheck %s

// CHECK: @foo2 = {{.*}}global ptr @foo1
// CHECK: declare extern_weak {{.*}}void @foo1()
// CHECK-NOT: extern_weak

struct S;
void __attribute__((weak)) foo1(struct S);
void (*foo2)(struct S) = foo1;
