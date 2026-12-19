; RUN: opt < %s -passes=instcombine -mtriple=x86_64-unknown-unknown -S | FileCheck %s

declare i32 @llvm.x86.sse.cvtss2si(<4 x float>)
declare i32 @llvm.x86.sse.cvttss2si(<4 x float>)

define i32 @plain_round(<4 x float> %x) {
; CHECK-LABEL: @plain_round(
; CHECK-NEXT:    [[X:%.*]] = extractelement <4 x float> [[X1:%.*]], i64 0
; CHECK-NEXT:    [[R:%.*]] = call i32 @llvm.x86.cvtss2si.i32(float [[X]])
; CHECK-NEXT:    ret i32 [[R]]
  %r = call i32 @llvm.x86.sse.cvtss2si(<4 x float> %x)
  ret i32 %r
}

define i32 @plain_trunc(<4 x float> %x) {
; CHECK-LABEL: @plain_trunc(
; CHECK-NEXT:    [[X:%.*]] = extractelement <4 x float> [[X1:%.*]], i64 0
; CHECK-NEXT:    [[R:%.*]] = call i32 @llvm.x86.cvttss2si.i32(float [[X]])
; CHECK-NEXT:    ret i32 [[R]]
  %r = call i32 @llvm.x86.sse.cvttss2si(<4 x float> %x)
  ret i32 %r
}
