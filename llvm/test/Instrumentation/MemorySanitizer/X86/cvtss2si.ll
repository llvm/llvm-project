; RUN: opt < %s -S -passes=msan | FileCheck %s

target triple = "x86_64-unknown-linux-gnu"

define i32 @scalar(float %x) sanitize_memory {
; CHECK-LABEL: @scalar(
; CHECK: icmp ne i32
; CHECK: call void @__msan_warning_noreturn()
; CHECK: call i32 @llvm.x86.cvtss2si.i32(float
  %r = call i32 @llvm.x86.cvtss2si.i32(float %x)
  ret i32 %r
}

define <4 x i32> @vector(<4 x float> %x) sanitize_memory {
; CHECK-LABEL: @vector(
; CHECK-NOT: call void @__msan_warning_noreturn()
; CHECK: icmp ne <4 x i32>
; CHECK: sext <4 x i1>
; CHECK: call <4 x i32> @llvm.x86.cvtss2si.v4i32(<4 x float>
; CHECK: store <4 x i32>
  %r = call <4 x i32> @llvm.x86.cvtss2si.v4i32(<4 x float> %x)
  ret <4 x i32> %r
}

define <4 x i32> @padded(float %x) sanitize_memory {
; CHECK-LABEL: @padded(
; CHECK-NOT: call void @__msan_warning_noreturn()
; CHECK: call <4 x i32> @llvm.x86.cvtss2si.v4i32(<4 x float>
; CHECK: store <4 x i32>
  %v = insertelement <4 x float> poison, float %x, i64 0
  %r = call <4 x i32> @llvm.x86.cvtss2si.v4i32(<4 x float> %v)
  ret <4 x i32> %r
}

declare i32 @llvm.x86.cvtss2si.i32(float)
declare <4 x i32> @llvm.x86.cvtss2si.v4i32(<4 x float>)
