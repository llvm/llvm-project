; Check that LTO diagnoses modules compiled with incompatible PIC data
; addressing models.
;
; RUN: split-file %s %t
; RUN: llvm-as %t/static-base.ll -o %t/static-base.bc
; RUN: llvm-as %t/text-relative.ll -o %t/text-relative.bc
; RUN: not llvm-lto2 run %t/static-base.bc %t/text-relative.bc -o %t.o \
; RUN:   -r=%t/static-base.bc,static_base,px \
; RUN:   -r=%t/text-relative.bc,text_relative,px 2>&1 | FileCheck %s

; CHECK: linking module flags 'pic-data-is-text-relative': IDs have conflicting values

;--- static-base.ll
target datalayout = "e-m:e-p:32:32-Fi8-i64:64-v128:64:128-a:0:32-n32-S64"
target triple = "armv7-none-eabi"

define void @static_base() {
  ret void
}

!llvm.module.flags = !{!0, !1}
!0 = !{i32 7, !"PIC Level", i32 2}
!1 = !{i32 1, !"pic-data-is-text-relative", i32 0}

;--- text-relative.ll
target datalayout = "e-m:e-p:32:32-Fi8-i64:64-v128:64:128-a:0:32-n32-S64"
target triple = "armv7-none-eabi"

define void @text_relative() {
  ret void
}

!llvm.module.flags = !{!0, !1}
!0 = !{i32 7, !"PIC Level", i32 2}
!1 = !{i32 1, !"pic-data-is-text-relative", i32 1}
