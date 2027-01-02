; Test that inliner skips @llvm.icall.branch.funnel
; RUN: opt < %s -passes=inline -S | FileCheck %s

target datalayout = "e-p:64:64"
target triple = "x86_64-unknown-linux-gnu"

declare void @llvm.icall.branch.funnel(...)

@vt = constant ptr @target
declare void @target(ptr)

; CHECK-LABEL: define void @fn_musttail(
define void @fn_musttail(ptr %sel) {
  call void (ptr, ...) @bf_musttail(ptr %sel)
  ; CHECK: call void (ptr, ...) @bf_musttail(
  ret void
}

; CHECK-LABEL: define internal void @bf_musttail(
define internal void @bf_musttail(ptr %sel, ...) {
  musttail call void (...) @llvm.icall.branch.funnel(ptr %sel, ptr @vt, ptr @target, ...)
  ; CHECK: musttail call void (...) @llvm.icall.branch.funnel(
  ret void
}

; CHECK-LABEL: define void @fn_musttail_always(
define void @fn_musttail_always(ptr %sel) {
  call void (ptr, ...) @bf_musttail_always(ptr %sel)
  ; CHECK: call void (ptr, ...) @bf_musttail_always(
  ret void
}

; CHECK-LABEL: define internal void @bf_musttail_always(
define internal void @bf_musttail_always(ptr %sel, ...) alwaysinline {
  musttail call void (...) @llvm.icall.branch.funnel(ptr %sel, ptr @vt, ptr @target, ...)
  ; CHECK: musttail call void (...) @llvm.icall.branch.funnel(
  ret void
}
