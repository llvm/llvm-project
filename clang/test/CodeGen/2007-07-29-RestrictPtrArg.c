// RUN: %clang_cc1 -emit-llvm %s -o - | FileCheck %s

// CHECK: define {{.*}}void @foo(ptr noalias noundef %myptr1, ptr noundef %myptr2)

void foo(int * __restrict myptr1, int * myptr2) {
  myptr1[0] = 0;
  myptr2[0] = 0;
}
