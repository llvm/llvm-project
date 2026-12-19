; RUN: opt < %s -passes=instsimplify -S | FileCheck %s

declare i32 @llvm.x86.cvtss2si.i32(float)
declare i32 @llvm.x86.cvttss2si.i32(float)
declare <4 x i32> @llvm.x86.cvtss2si.v4i32(<4 x float>)
declare <2 x i32> @llvm.x86.cvttss2si.v2i32(<2 x float>)

; Exact integers fold. 1.5 does not: cvtss2si follows MXCSR.
define i32 @exact_round() {
; CHECK-LABEL: @exact_round(
; CHECK-NEXT: ret i32 3
  %r = call i32 @llvm.x86.cvtss2si.i32(float 3.0)
  ret i32 %r
}

define i32 @inexact_round() {
; CHECK-LABEL: @inexact_round(
; CHECK: call i32 @llvm.x86.cvtss2si.i32(float 1.500000e+00)
  %r = call i32 @llvm.x86.cvtss2si.i32(float 1.5)
  ret i32 %r
}

; cvttss2si truncates toward zero, so an inexact value does fold.
define i32 @inexact_trunc() {
; CHECK-LABEL: @inexact_trunc(
; CHECK-NEXT: ret i32 1
  %r = call i32 @llvm.x86.cvttss2si.i32(float 1.5)
  ret i32 %r
}

define i32 @nan_round() {
; CHECK-LABEL: @nan_round(
; CHECK: call i32 @llvm.x86.cvtss2si.i32(float +qnan)
  %r = call i32 @llvm.x86.cvtss2si.i32(float 0x7FF8000000000000)
  ret i32 %r
}

define i32 @inf_trunc() {
; CHECK-LABEL: @inf_trunc(
; CHECK: call i32 @llvm.x86.cvttss2si.i32(float +inf)
  %r = call i32 @llvm.x86.cvttss2si.i32(float 0x7FF0000000000000)
  ret i32 %r
}

define i32 @overflow_round() {
; CHECK-LABEL: @overflow_round(
; CHECK: call i32 @llvm.x86.cvtss2si.i32(float f0x4F000000)
  %r = call i32 @llvm.x86.cvtss2si.i32(float 0x41E0000000000000)
  ret i32 %r
}

define i32 @strict_exact() strictfp {
; CHECK-LABEL: @strict_exact(
; CHECK: call i32 @llvm.x86.cvtss2si.i32(float 3.000000e+00)
  %r = call i32 @llvm.x86.cvtss2si.i32(float 3.0) strictfp
  ret i32 %r
}

define <4 x i32> @splat_round() {
; CHECK-LABEL: @splat_round(
; CHECK-NEXT: ret <4 x i32> splat (i32 3)
  %r = call <4 x i32> @llvm.x86.cvtss2si.v4i32(<4 x float> <float 3.0, float 3.0, float 3.0, float 3.0>)
  ret <4 x i32> %r
}

define <2 x i32> @nonsplat_trunc() {
; CHECK-LABEL: @nonsplat_trunc(
; CHECK: call <2 x i32> @llvm.x86.cvttss2si.v2i32
  %r = call <2 x i32> @llvm.x86.cvttss2si.v2i32(<2 x float> <float 1.5, float 0x7FF8000000000000>)
  ret <2 x i32> %r
}
