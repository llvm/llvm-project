// RUN: %clang_cc1 -triple x86_64 -emit-llvm -disable-llvm-passes -o - %s | FileCheck %s --implicit-check-not=strlen.inline
//
// An inline builtin clone must not be registered in global ctors/dtors: if a
// non-inline definition later shadows and erases the `.inline` clone, raw
// pointers in GlobalCtors/GlobalDtors would dangle.

typedef unsigned long size_t;

extern inline __attribute__((always_inline)) __attribute__((gnu_inline))
__attribute__((constructor)) __attribute__((destructor))
size_t strlen(const char *s) {
  return 1;
}

size_t call_strlen(const char *s) {
  return strlen(s);
}

size_t strlen(const char *s) {
  return 2;
}

// CHECK: @llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 65535, ptr @strlen, ptr null }]
// CHECK: @llvm.global_dtors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 65535, ptr @strlen, ptr null }]
