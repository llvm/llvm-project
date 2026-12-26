// RUN: %clang_cc1 %s -E | FileCheck %s

// CHECK: pre: 1 1 X
// CHECK: nopre: 1A(X)

/* Preexpansion of argument. */
#define A(X) 1 X
pre: A(A(X))

/* The ## operator disables preexpansion. */
#undef A
#define A(X) 1 ## X
nopre: A(A(X))

