// RUN: %clang_cc1 %s -E | FileCheck %s

// CHECK: foo(A, )

#define X(Y) foo(A, Y)
X()

