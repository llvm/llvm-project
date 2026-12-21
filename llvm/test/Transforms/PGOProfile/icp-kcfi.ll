; RUN: opt < %s -passes=pgo-icall-prom -pass-remarks-missed=pgo-icall-prom -S 2>&1 | FileCheck %s

;; Verify that indirect call promotion rejects targets whose !kcfi_type
;; metadata is missing or does not match the call site's "kcfi" operand bundle.

; CHECK: remark: <unknown>:0:0: Cannot promote indirect call to wrong_type (count=800): KCFI type mismatch
; CHECK: remark: <unknown>:0:0: Cannot promote indirect call to missing_type (count=900): KCFI type mismatch

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define i32 @wrong_type(ptr %obj) !kcfi_type !0 {
  ret i32 1
}

define i32 @missing_type(ptr %obj) {
  ret i32 2
}

define i32 @matching_type(ptr %obj) !kcfi_type !1 {
  ret i32 3
}

define i32 @vcall_kcfi(ptr %obj) {
; CHECK-LABEL: define i32 @vcall_kcfi(ptr %obj)
; CHECK-NOT: @wrong_type
; CHECK: icmp eq ptr %vfn, @matching_type
; CHECK: call i32 @matching_type(ptr %obj) [ "kcfi"(i32 1234) ]
; CHECK-NOT: @wrong_type
; CHECK: call i32 %vfn(ptr %obj) [ "kcfi"(i32 1234) ]
  %vtable = load ptr, ptr %obj, align 8
  %vfn = load ptr, ptr %vtable, align 8
  %res = call i32 %vfn(ptr %obj) [ "kcfi"(i32 1234) ], !prof !2
  ret i32 %res
}

define i32 @vcall_kcfi_missing_type(ptr %obj) {
; CHECK-LABEL: define i32 @vcall_kcfi_missing_type(ptr %obj)
; CHECK-NOT: @missing_type
; CHECK: call i32 %vfn(ptr %obj) [ "kcfi"(i32 1234) ]
  %vtable = load ptr, ptr %obj, align 8
  %vfn = load ptr, ptr %vtable, align 8
  %res = call i32 %vfn(ptr %obj) [ "kcfi"(i32 1234) ], !prof !3
  ret i32 %res
}

;; An uninstrumented call site without a "kcfi" bundle can still promote a
;; target that carries !kcfi_type metadata.
define i32 @uninstrumented_caller(ptr %fn, ptr %obj) {
; CHECK-LABEL: define i32 @uninstrumented_caller(ptr %fn, ptr %obj)
; CHECK: icmp eq ptr %fn, @wrong_type
; CHECK: call i32 @wrong_type(ptr %obj)
  %res = call i32 %fn(ptr %obj), !prof !4
  ret i32 %res
}

!0 = !{i32 5678}
!1 = !{i32 1234}
!2 = !{!"VP", i32 0, i64 2000, i64 -1198770316688249889, i64 900, i64 -301897146475309941, i64 800}
!3 = !{!"VP", i32 0, i64 1000, i64 -3589937042334932623, i64 900}
!4 = !{!"VP", i32 0, i64 1000, i64 -301897146475309941, i64 900}
