; RUN: opt < %s -passes="print<cost-model>" 2>&1 -disable-output -mtriple=i686-- -mattr=+sse,-sse2 | FileCheck %s

define void @cvtss2si() {
; CHECK-LABEL: 'cvtss2si'
; CHECK: Found an estimated cost of 1 for instruction:   %I32 = call i32 @llvm.x86.cvtss2si.i32
; CHECK: Invalid cost for instruction:   %V4 = call <4 x i32> @llvm.x86.cvtss2si.v4i32
  %I32 = call i32 @llvm.x86.cvtss2si.i32(float poison)
  %V4 = call <4 x i32> @llvm.x86.cvtss2si.v4i32(<4 x float> poison)
  ret void
}

declare i32 @llvm.x86.cvtss2si.i32(float)
declare <4 x i32> @llvm.x86.cvtss2si.v4i32(<4 x float>)
