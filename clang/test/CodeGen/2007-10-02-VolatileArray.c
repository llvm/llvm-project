// RUN: %clang_cc1 -emit-llvm %s -o - | FileCheck %s

// CHECK-LABEL: @foo(
// CHECK: store volatile i32 0, ptr %{{.*}}, align 4

// PR1647

void foo(volatile int *p)
{
p[0] = 0;
}
