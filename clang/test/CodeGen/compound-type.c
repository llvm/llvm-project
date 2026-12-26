// RUN: %clang_cc1 < %s -emit-llvm -triple i686-pc-linux-gnu | FileCheck %s

// CHECK-LABEL: @c(
// CHECK: [[SHL:%.*]] = shl i32
// CHECK-NEXT: trunc i32 [[SHL]] to i8

// CHECK-LABEL: @d(
// CHECK: [[DIV:%.*]] = sdiv i32
// CHECK-NEXT: trunc i32 [[DIV]] to i8

unsigned char a,b;
void c(void) {a <<= b;}
void d(void) {a /= b;}
