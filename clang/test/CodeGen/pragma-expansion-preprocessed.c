// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o - | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -E %s -o %t.i
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm -x cpp-output %t.i -o - | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fms-extensions -E %s -o %t.ms.i
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fms-extensions -emit-llvm -x cpp-output %t.ms.i -o - | FileCheck %s

#define N 1
#define SYM wsym
#define SYMBOL_NAME(x) x
#define RM FE_UPWARD

#pragma pack(N)
struct S { char a; int b; };
int size = sizeof(struct S);
#pragma pack()
// CHECK: @size = {{.*}}global i32 5

#pragma STDC FENV_ROUND RM
float up = 0x1.000001p0;
#pragma STDC FENV_ROUND FE_TONEAREST
// CHECK: @up = {{.*}}global float f0x3F800001

#pragma weak SYM
int wsym;
// CHECK: @wsym = weak {{.*}}global i32 0

#pragma redefine_extname foo_c SYMBOL_NAME(foo)
int foo_c(void);
int call(void) { return foo_c(); }
// CHECK: call i32 @foo()
// CHECK: declare i32 @foo()
