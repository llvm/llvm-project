// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -fclangir -clangir-disable-passes -emit-cir %s -o - | FileCheck %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -fclangir -emit-llvm %s -o - | FileCheck %s --check-prefix=LLVM

extern "C" __attribute__((naked)) int identity_noexcept(int value) noexcept {
  __asm__("movl %edi, %eax; retq");
}

// CIR-LABEL: cir.func {{.*}}@identity_noexcept(
// CIR: cir.try {
// CIR: {"movl %edi, %eax; retq"
// CIR-NEXT: cir.unreachable
// CIR: cir.eh.terminate
// CIR-NEXT: }
// CIR-NEXT: cir.unreachable
// CIR-NOT: cir.return

// LLVM-LABEL: define {{.*}}i32 @identity_noexcept(
// LLVM: call void asm sideeffect "movl %edi, %eax; retq"
// LLVM-NEXT: unreachable
