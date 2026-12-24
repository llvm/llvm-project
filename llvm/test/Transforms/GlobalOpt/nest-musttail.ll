; RUN: opt -passes=globalopt -S < %s | FileCheck %s

; GlobalOpt removes 'nest' from internal functions whose address isn't taken.
; It must not do that when the function forwards its arguments with a
; musttail call, like the branch funnels that WholeProgramDevirt creates:
; the vtable is passed in the nest register so the other argument registers
; can be forwarded to the target as they are.

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@vt1 = constant [1 x ptr] [ptr @f1]
@vt2 = constant [1 x ptr] [ptr @f2]

declare void @llvm.icall.branch.funnel(...)

define void @f1(ptr %this) {
  ret void
}

define void @f2(ptr %this) {
  ret void
}

; CHECK-LABEL: define internal void @branch_funnel(ptr nest %0, ...)
; CHECK: musttail call void (...) @llvm.icall.branch.funnel(ptr %0,
define internal void @branch_funnel(ptr nest %0, ...) {
  musttail call void (...) @llvm.icall.branch.funnel(ptr %0, ptr @vt1, ptr @f1, ptr @vt2, ptr @f2, ...)
  ret void
}

; CHECK-LABEL: define void @caller(
; CHECK: call void (ptr, ...) @branch_funnel(ptr nest %vtable, ptr %obj)
define void @caller(ptr %obj) {
  %vtable = load ptr, ptr %obj
  call void (ptr, ...) @branch_funnel(ptr nest %vtable, ptr %obj)
  ret void
}

; Without a musttail call the attribute can still go away.
; CHECK-LABEL: define internal fastcc void @plain(ptr %p)
define internal void @plain(ptr nest %p) {
  ret void
}

; CHECK-LABEL: define void @caller2(
; CHECK: call fastcc void @plain(ptr %p)
define void @caller2(ptr %p) {
  call void @plain(ptr nest %p)
  ret void
}
