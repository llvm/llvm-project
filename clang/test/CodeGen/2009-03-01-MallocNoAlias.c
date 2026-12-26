// RUN: %clang_cc1 %s -emit-llvm -o - | FileCheck %s

// CHECK: define {{.*}}noalias ptr @foo()

void * __attribute__ ((malloc)) foo (void) { return 0; }
