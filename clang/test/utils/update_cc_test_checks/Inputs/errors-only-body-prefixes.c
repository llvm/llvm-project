// RUN: %clang_cc1 -emit-llvm -o - %s | FileCheck %s --check-prefix=LLVM

int zero(void) { return 0; }
