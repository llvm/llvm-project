// RUN: %clang_cc1 %s -emit-llvm -o - | FileCheck %s

// CHECK-LABEL: @foo(
// CHECK: call {{.*}}i32 (ptr, ...) @printf(ptr noundef @printf)
// CHECK: declare {{.*}}i32 @printf(ptr noundef, ...)
// CHECK-NOT: declare{{.*}}printf

// PR3612

int printf(const char *, ...);

int foo(void) {
  return printf((const char*)printf);
}
