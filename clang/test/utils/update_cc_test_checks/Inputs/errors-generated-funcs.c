// RUN: %clang_cc1 -fclangir -emit-cir -o - %s | FileCheck %s --check-prefixes=C,CIR

int zero(void) { return 0; }
