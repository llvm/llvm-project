;; With -mstack-protector-guard=tls, the stack cookie is loaded from
;; UGP + -mstack-protector-guard-offset instead of __stack_chk_guard.

; RUN: split-file %s %t
; RUN: cat %t/main.ll %t/a.ll > %t/a2.ll
; RUN: cat %t/main.ll %t/b.ll > %t/b2.ll
; RUN: cat %t/main.ll %t/c.ll > %t/c2.ll
; RUN: cat %t/main.ll %t/d.ll > %t/d2.ll
; RUN: llc -mtriple=hexagon < %t/a2.ll | FileCheck --check-prefixes=CHECK,CHECK-SMALL %s
; RUN: llc -mtriple=hexagon < %t/b2.ll | FileCheck --check-prefixes=CHECK,CHECK-ZERO %s
; RUN: llc -mtriple=hexagon < %t/c2.ll | FileCheck --check-prefixes=CHECK,CHECK-NEG %s
; RUN: llc -mtriple=hexagon < %t/d2.ll | FileCheck --check-prefixes=CHECK,CHECK-LARGE %s

;--- main.ll
declare void @baz(ptr)

define void @foo(i32 %t) sspstrong nounwind {
  %vla = alloca i32, i32 %t, align 4
  call void @baz(ptr %vla)
  ret void
}
!llvm.module.flags = !{!1, !2}
!1 = !{i32 2, !"stack-protector-guard", !"tls"}

;--- a.ll
!2 = !{i32 2, !"stack-protector-guard-offset", i32 500}

;--- b.ll
!2 = !{i32 2, !"stack-protector-guard-offset", i32 0}

;--- c.ll
!2 = !{i32 2, !"stack-protector-guard-offset", i32 -16}

;--- d.ll
!2 = !{i32 2, !"stack-protector-guard-offset", i32 8192}

;; Offsets that do not fit in the memw immediate use a constant extender (##).
; CHECK-LABEL: foo:
; CHECK-NOT: __stack_chk_guard
; CHECK: [[TP:r[0-9]+]] = ugp
; CHECK-SMALL: memw([[TP]]+#500)
; CHECK-SMALL: memw([[TP]]+#500)
; CHECK-ZERO: memw([[TP]]+#0)
; CHECK-ZERO: memw([[TP]]+#0)
; CHECK-NEG: memw([[TP]]+#-16)
; CHECK-NEG: memw([[TP]]+#-16)
; CHECK-LARGE: memw([[TP]]+##8192)
; CHECK-LARGE: memw([[TP]]+##8192)
; CHECK-NOT: __stack_chk_guard
; CHECK: call __stack_chk_fail
