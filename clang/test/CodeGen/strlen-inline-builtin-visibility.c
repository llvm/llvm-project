// RUN: %clang_cc1 -triple x86_64 -emit-llvm -disable-llvm-passes -o - %s | FileCheck %s
//
// The external declaration of an inline builtin is left as it was created, so
// visibility added on the inline definition after a first use is not applied
// to it. The `.inline` clone stays internal.

typedef unsigned long size_t;

size_t strlen(const char *s);
void *strlen_ptr = strlen;

extern inline __attribute__((always_inline)) __attribute__((gnu_inline))
__attribute__((visibility("hidden")))
size_t strlen(const char *s) {
  return 0;
}

size_t call_strlen(const char *s) {
  return strlen(s);
}

// CHECK: declare i64 @strlen(
// CHECK: define internal i64 @strlen.inline(
