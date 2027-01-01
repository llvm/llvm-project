// RUN: %clang_cc1 %s -emit-llvm -o - | opt -O3 | llc | FileCheck %s

// CHECK-NOT: _foo2

void foo(void) __asm__("foo2");

void bar(void) {
  foo();
}
