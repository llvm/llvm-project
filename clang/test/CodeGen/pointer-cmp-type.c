// RUN: %clang_cc1 -emit-llvm %s -o - | FileCheck %s

// CHECK-LABEL: @a(
// CHECK: icmp ult ptr %{{.*}}, %{{.*}}

int a(char* a, char* b) {return a<b;}
