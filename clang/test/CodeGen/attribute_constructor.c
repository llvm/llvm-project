// RUN: %clang_cc1 %s -emit-llvm -o - | FileCheck %s

// CHECK: @llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 65535, ptr @foo, ptr null }]

extern int bar();
void foo(void) __attribute__((constructor));
void foo(void) {
  bar();
}
