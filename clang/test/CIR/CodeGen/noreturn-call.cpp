// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=LLVM

struct C { ~C(); };
struct Agg { int a[8]; };
[[noreturn]] void stop();
[[noreturn]] Agg stop_agg();

void call_in_cleanup() {
  C c;
  stop();
}

// CIR-LABEL: cir.func {{.*}} @_Z15call_in_cleanupv
// CIR:         cir.cleanup.scope {
// CIR-NEXT:      cir.call @_Z4stopv()
// CIR-NEXT:      cir.unreachable

// LLVM-LABEL: define {{.*}} void @_Z15call_in_cleanupv
// LLVM:         invoke void @_Z4stopv()
// LLVM-NEXT:      to label %[[CONT:.*]] unwind
// LLVM:       [[CONT]]:
// LLVM-NEXT:    unreachable

Agg returns_sret() {
  return stop_agg();
}

// CIR-LABEL: cir.func {{.*}} @_Z12returns_sretv
// CIR:         cir.call @_Z8stop_aggv(
// CIR-NEXT:    cir.unreachable

// LLVM-LABEL: define {{.*}} void @_Z12returns_sretv
// LLVM:         call void @_Z8stop_aggv(
// LLVM-NEXT:    unreachable
