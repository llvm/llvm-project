; RUN: opt -S -passes=instcombine < %s | FileCheck %s

target datalayout = "e-p:64:64:64:32"

define i64 @non_inbounds_gep_narrow_index(ptr %p) {
; CHECK-LABEL: @non_inbounds_gep_narrow_index(
; CHECK: [[G:%.*]] = getelementptr i8, ptr %p, i32 1
; CHECK: [[BASE:%.*]] = ptrtoint ptr %p to i64
; CHECK: [[GEPPTR:%.*]] = ptrtoint ptr [[G]] to i64
; CHECK: [[DIFF:%.*]] = sub i64 [[GEPPTR]], [[BASE]]
; CHECK: ret i64 [[DIFF]]
  %g = getelementptr i8, ptr %p, i32 1
  %base = ptrtoint ptr %p to i64
  %gep = ptrtoint ptr %g to i64
  %diff = sub i64 %gep, %base
  ret i64 %diff
}

define i32 @narrow_result_can_fold(ptr %p) {
; CHECK-LABEL: @narrow_result_can_fold(
; CHECK: ret i32 1
  %g = getelementptr i8, ptr %p, i32 1
  %base = ptrtoint ptr %p to i32
  %gep = ptrtoint ptr %g to i32
  %diff = sub i32 %gep, %base
  ret i32 %diff
}
