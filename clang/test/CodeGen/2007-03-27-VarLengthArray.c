// RUN: %clang_cc1 -emit-llvm %s -o - | FileCheck %s

// CHECK: getelementptr inbounds [4 x i8], ptr %{{vla|[0-9]}}
extern void f(int *);
int e(int m, int n) {
  int x[n];
  f(x);
  return x[m];
}
