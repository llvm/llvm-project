// RUN: %clang_cc1 -emit-llvm %s -o - -O1 -triple=x86_64-gnu-linux | FileCheck %s

// CHECK-LABEL: @a(
// CHECK-NEXT: entry:
// CHECK-NEXT: ret i64 -1

// PR3709
long long a(void) { return (long long)(int*)-1;}

