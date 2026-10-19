; RUN: opt < %s -passes=tsan -capture-tracking-max-uses-to-explore=4 -tsan-capture-max-uses=8 -S | FileCheck %s --check-prefixes=CHECK,MANY
; RUN: opt < %s -passes=tsan -capture-tracking-max-uses-to-explore=4 -tsan-capture-max-uses=3 -S | FileCheck %s --check-prefixes=CHECK,FEW
; RUN: opt < %s -passes=tsan -capture-tracking-max-uses-to-explore=4 -tsan-capture-max-uses=0 -S | FileCheck %s --check-prefixes=CHECK,FEW
; RUN: opt < %s -passes=tsan -capture-tracking-max-uses-to-explore=8 -tsan-capture-max-uses=3 -S | FileCheck %s --check-prefixes=CHECK,MANY

; Whether an alloca is captured is decided by exploring the uses of the
; alloca and of pointers derived from it, up to the larger of
; -tsan-capture-max-uses and -capture-tracking-max-uses-to-explore. Past the
; limit the alloca counts as captured and its accesses are instrumented. Below,
; x has 6 uses, none of which captures it.

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

declare void @use(ptr captures(none))
declare void @escape(ptr)

define void @many_uses() sanitize_thread {
; CHECK-LABEL: define void @many_uses(
; MANY-NOT:      call void @__tsan_write4(ptr %x)
; FEW:           call void @__tsan_write4(ptr %x)
; CHECK:         ret void
;
  %x = alloca i32, align 4
  call void @use(ptr %x)
  call void @use(ptr %x)
  call void @use(ptr %x)
  call void @use(ptr %x)
  call void @use(ptr %x)
  store i32 1, ptr %x, align 4
  ret void
}

; Control: one of the uses captures x. The store stays at every limit.
define void @many_uses_captured() sanitize_thread {
; CHECK-LABEL: define void @many_uses_captured(
; CHECK:         call void @__tsan_write4(ptr %x)
; CHECK:         ret void
;
  %x = alloca i32, align 4
  call void @use(ptr %x)
  call void @use(ptr %x)
  call void @use(ptr %x)
  call void @use(ptr %x)
  call void @escape(ptr %x)
  store i32 1, ptr %x, align 4
  ret void
}
