; Test that the "alloc-token-extended" call-site attribute enables extended
; coverage per call, and that -alloc-token-extended overrides it.
;
; RUN: opt < %s -passes='inferattrs,alloc-token<mode=increment>' -S | FileCheck %s --check-prefixes=CHECK,ATTR
; RUN: opt < %s -passes='inferattrs,alloc-token<mode=increment>' -alloc-token-extended=0 -S | FileCheck %s --check-prefixes=CHECK,OFF
; RUN: opt < %s -passes='inferattrs,alloc-token<mode=increment>' -alloc-token-extended=1 -S | FileCheck %s --check-prefixes=CHECK,ON

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"

declare ptr @custom_malloc(i64)

define void @test() sanitize_alloc_token {
; CHECK-LABEL: define void @test(
; ATTR: call ptr @__alloc_token_custom_malloc(i64 8, i64 0)
; ATTR: call ptr @custom_malloc(i64 8)
; OFF:  call ptr @custom_malloc(i64 8)
; OFF:  call ptr @custom_malloc(i64 8)
; ON:   call ptr @__alloc_token_custom_malloc(i64 8, i64 0)
; ON:   call ptr @__alloc_token_custom_malloc(i64 8, i64 1)
  %1 = call ptr @custom_malloc(i64 8) #0, !alloc_token !0
  %2 = call ptr @custom_malloc(i64 8), !alloc_token !0
  ret void
}

attributes #0 = { "alloc-token-extended" }

!0 = !{!"int", i1 0}
