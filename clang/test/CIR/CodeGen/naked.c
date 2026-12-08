// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o - | FileCheck %s --check-prefixes=CIR,C
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o - | FileCheck %s --check-prefixes=LLVM,LLVM-C
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -x c++ -fclangir -emit-cir %s -o - | FileCheck %s --check-prefixes=CIR,CXX
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -x c++ -fclangir -emit-llvm %s -o - | FileCheck %s --check-prefixes=LLVM,LLVM-CXX

#ifndef __cplusplus
__attribute__((naked)) int identity(int value) {
  __asm__("movl %edi, %eax; retq");
}
// C-LABEL: cir.func {{.*}}@identity(
// LLVM-C-LABEL: define {{.*}}@identity(
#else
struct S {
  void f(int);
};

__attribute__((naked)) void S::f(int value) {
  __asm__("retq");
}
// CXX-LABEL: cir.func {{.*}}@_ZN1S1fEi(
// LLVM-CXX-LABEL: define {{.*}}@_ZN1S1fEi(
#endif

// CIR-SAME: attributes {{.*}}naked
// CIR-NEXT: cir.asm
// C: {"movl %edi, %eax; retq"
// CXX: {"retq"
// CIR-NEXT: cir.unreachable

// LLVM-SAME: #[[ATTR:[0-9]+]]
// LLVM-NOT: alloca
// LLVM-NOT: store
// LLVM: call void asm sideeffect
// LLVM-NEXT: unreachable
// LLVM: attributes #[[ATTR]] = { {{.*}}naked
