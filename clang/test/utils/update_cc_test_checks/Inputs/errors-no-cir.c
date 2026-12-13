// RUN: %clang_cc1 -fclangir -emit-llvm -o - %s | FileCheck %s

int zero(void) { return 0; }
