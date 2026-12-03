// RUN: %clang_cc1 -triple x86_64 -emit-llvm -disable-llvm-passes -o - %s | FileCheck %s
//
// The external declaration of an inline builtin is left as a plain
// declaration, so `weak` makes it `extern_weak` as for any other declaration.
// The `.inline` clone stays internal.

typedef unsigned long size_t;

extern inline __attribute__((always_inline)) __attribute__((gnu_inline))
__attribute__((weak))
size_t strlen(const char *s) {
  return 0;
}

size_t call_strlen(const char *s) {
  return strlen(s);
}

// CHECK: declare extern_weak i64 @strlen(
// CHECK: define internal i64 @strlen.inline(
