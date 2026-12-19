; Check that ThinLTO restores the static-base PIC data setting from bitcode
; module flags when creating the backend target machine.
;
; RUN: opt -module-hash -module-summary -thinlto-bc %s -o %t.bc
; RUN: llvm-lto2 run %t.bc -filetype=asm -o %t.s -r=%t.bc,get_x,px \
; RUN:   -r=%t.bc,x
; RUN: FileCheck %s < %t.s.1

; REQUIRES: arm-registered-target

target datalayout = "e-m:e-p:32:32-Fi8-i64:64-v128:64:128-a:0:32-n32-S64"
target triple = "armv7-none-eabi"

@x = external global i32

define ptr @get_x() {
entry:
  ret ptr @x
}

; CHECK-LABEL: get_x:
; CHECK: {{.*}}r9
; CHECK: .long x(GOT)
; CHECK-NOT: x(GOT_PREL)

!llvm.module.flags = !{!0, !1}

!0 = !{i32 7, !"PIC Level", i32 2}
!1 = !{i32 1, !"pic-data-is-text-relative", i32 0}
