// RUN: %clang_cc1 %s -triple=i686-pc-linux-gnu -emit-llvm -o - | FileCheck %s

// CHECK: asm "", "={ax},={bx},{cx},{dx},{si},{di},{st},{st(1)},

void test1(void) {
  int d1, d2;
  asm ("" : "=a" (d1), "=b" (d2) :
       "c" (0), "d" (0), "S" (0), "D" (0), "t" (0), "u" (0));
}
