; RUN: opt < %s -passes="instcombine,gvn,instcombine" -S | FileCheck %s

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"

declare void @use64(i64)
declare void @other()

define void @icmp_eq_trunc_lshr_multiuse(i64 %x) {
; CHECK-LABEL: @icmp_eq_trunc_lshr_multiuse(
; CHECK:       [[SHR:%.*]] = lshr i64 %x, 32
; CHECK:       [[AND:%.*]] = and i64 [[SHR]], 255
; CHECK:       [[CMP:%.*]] = icmp eq i64 [[AND]], 0
; CHECK:       br i1 [[CMP]], label %zero, label %nonzero
; CHECK:       call void @other()
; CHECK:       call void @use64(i64 [[AND]])
;
entry:
  %s = lshr i64 %x, 32
  %t = trunc i64 %s to i8
  %c = icmp eq i8 %t, 0
  br i1 %c, label %zero, label %nonzero

zero:
  call void @other()
  ret void

nonzero:
  %idx = and i64 %s, 255
  call void @use64(i64 %idx)
  ret void
}