// RUN: %clang_cc1 -E %s | FileCheck %s

// CHECK: !!

#define A(B,C) B ## C

!A(,)!

