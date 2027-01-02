// RUN: %clang_cc1 -E %s | FileCheck %s

// CHECK: xxx-xxx

#define foo(return) return-return

foo(xxx)

