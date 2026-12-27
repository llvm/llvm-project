// RUN: %clang_cc1 -fclangir -emit-llvm -o - %s | FileCheck %s

int foo(void) { return 0; }
