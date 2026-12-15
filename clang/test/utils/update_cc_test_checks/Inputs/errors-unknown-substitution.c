// RUN: %clang_cc1_no_such_substitution -emit-llvm -o - %s | FileCheck %s

int foo(void) { return 0; }
