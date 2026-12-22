// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=LLVM

_Noreturn void stop(void);
_Noreturn int stop_int(void);

int falls_off_after_call(void) {
  stop();
}

// CIR-LABEL: cir.func {{.*}} @falls_off_after_call
// CIR:         cir.call @stop()
// CIR-NEXT:    cir.unreachable

// LLVM-LABEL: define {{.*}} i32 @falls_off_after_call
// LLVM:         call void @stop()
// LLVM-NEXT:    unreachable

int call_in_conditional(int x) {
  return x ? stop_int() : 1;
}

// CIR-LABEL: cir.func {{.*}} @call_in_conditional
// CIR:         cir.ternary
// CIR:           cir.call @stop_int()
// CIR-NEXT:      cir.unreachable

// LLVM-LABEL: define {{.*}} i32 @call_in_conditional
// LLVM:         call i32 @stop_int()
// LLVM-NEXT:    unreachable
