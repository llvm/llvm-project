// RUN: %clang_cc1 -triple x86_64 -DATTR='__attribute__((used))' -emit-llvm -disable-llvm-passes -o - %s | FileCheck %s
// RUN: %clang_cc1 -triple x86_64 -DATTR='__attribute__((retain))' -emit-llvm -disable-llvm-passes -o - %s | FileCheck %s
// RUN: %clang_cc1 -triple x86_64 -DATTR= -fsymbol-partition=part1 -emit-llvm -disable-llvm-passes -o - %s | FileCheck %s
// RUN: %clang_cc1 -triple x86_64 -DATTR= -fkeep-inline-functions -emit-llvm -disable-llvm-passes -o - %s | FileCheck %s
//
// The `.inline` clone of an inline builtin is not the symbol of the
// declaration, so it must not get symbol properties of the declaration such
// as `used`, `retain`, a symbol partition or `-fkeep-inline-functions`.
//
// The builtin is not `extern`, because `-fkeep-inline-functions` does not
// apply to `extern inline gnu_inline` functions.

typedef unsigned long size_t;

inline __attribute__((always_inline)) __attribute__((gnu_inline)) ATTR
size_t strlen(const char *s) {
  return 0;
}

size_t call_strlen(const char *s) {
  return strlen(s);
}

// CHECK-NOT: @llvm.used
// CHECK-NOT: @llvm.compiler.used
// CHECK: define internal i64 @strlen.inline(ptr noundef %s) #{{[0-9]+}} {
