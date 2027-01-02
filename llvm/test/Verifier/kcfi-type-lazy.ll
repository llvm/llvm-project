; RUN: llvm-as %s -o %t.bc
; RUN: llvm-extract -func=g %t.bc -S -o - | FileCheck %s

;; The bitcode writer stores !kcfi_type of function definitions as a
;; module-level attachment, so a lazily loaded module has it on @f before @f is
;; materialized. llvm-extract verifies the module right after loading it lazily,
;; and the verifier must accept !kcfi_type on the unmaterialized @f.

; CHECK-DAG: declare void @f()
; CHECK-DAG: define void @g() !kcfi_type ![[#]] {

define void @f() !kcfi_type !0 {
  ret void
}

define void @g() !kcfi_type !0 {
  call void @f()
  ret void
}

!llvm.module.flags = !{!1}

!0 = !{i32 12345678}
!1 = !{i32 4, !"kcfi", i32 1}
