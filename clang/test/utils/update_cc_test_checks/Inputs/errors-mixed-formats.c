// RUN: %clang_cc1 -emit-llvm -o - %s | FileCheck %s --check-prefixes=C,LLVM
// RUN: %clang_cc1 -fclangir -emit-cir -o - %s | FileCheck %s --check-prefixes=C,LLVM

int zero(void) { return 0; }
