; RUN: opt -passes='scalarizer<min-bits=160>' -S < %s | FileCheck %s

define <16 x i32> @split(<16 x float> %x) {
; CHECK-LABEL: define <16 x i32> @split(
; CHECK: call <5 x i32> @llvm.x86.cvtss2si.v5i32
; CHECK: call i32 @llvm.x86.cvtss2si.i32
  %r = call <16 x i32> @llvm.x86.cvtss2si.v16i32(<16 x float> %x)
  ret <16 x i32> %r
}

declare <16 x i32> @llvm.x86.cvtss2si.v16i32(<16 x float>)
