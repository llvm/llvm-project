// RUN: %clang_cc1 %s -emit-llvm -o - | FileCheck %s

// CHECK-LABEL: @bar(
// CHECK: call void asm sideeffect "", "{{.*}}"() [[ATTR:#[0-9]+]]
// CHECK: attributes [[ATTR]] = { nounwind }

void bar(void) { asm (""); }
