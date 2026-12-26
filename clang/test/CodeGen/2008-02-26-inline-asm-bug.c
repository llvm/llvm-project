// RUN: %clang_cc1 -emit-llvm < %s | FileCheck %s

// CHECK-LABEL: @f(
// CHECK: call i32 asm "$0,$1", "=r,r{{.*}}"(i32 %{{.*}})

void f(void) {
  int d1, d2;
  asm("%0,%1": "=r" (d1) : "r" (d2));
}
