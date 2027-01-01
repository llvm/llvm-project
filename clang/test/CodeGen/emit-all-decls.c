// RUN: %clang_cc1 -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -femit-all-decls -emit-llvm -o - %s | FileCheck --check-prefix=ALL %s

// CHECK-NOT: @foo

// ALL: define internal void @foo()

static void foo(void) {
  
}
