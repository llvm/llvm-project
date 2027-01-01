// RUN: %clang_cc1 %s -emit-llvm -o - | FileCheck %s

// CHECK: @TheGlobal = {{(dso_local )?}}global i32 1

extern int TheGlobal;
int foo(void) { return TheGlobal; }
int TheGlobal = 1;
