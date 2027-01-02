; RUN: split-file %s %t
; RUN: not opt -passes=verify -disable-output %t/wrong-source.ll 2>&1 | FileCheck %s --check-prefix=SOURCE
; RUN: not opt -passes=verify -disable-output %t/wrong-result.ll 2>&1 | FileCheck %s --check-prefix=RESULT
; RUN: not opt -passes=verify -disable-output %t/scalable.ll 2>&1 | FileCheck %s --check-prefix=SCALABLE
; RUN: opt -passes=verify -disable-output %t/odd-width.ll

; SOURCE: intrinsic argument 0 type expected float, but got double

;--- wrong-source.ll
define i32 @wrong_source(double %x) {
  %r = call i32 @llvm.x86.cvtss2si.i32(double %x)
  ret i32 %r
}

declare i32 @llvm.x86.cvtss2si.i32(double)

;--- wrong-result.ll
; RESULT: intrinsic return type (overload type 0) expected any scalar or fixed i32 vector, but got i64
define i64 @wrong_result(float %x) {
  %r = call i64 @llvm.x86.cvtss2si.i64(float %x)
  ret i64 %r
}

declare i64 @llvm.x86.cvtss2si.i64(float)

;--- scalable.ll
; SCALABLE: intrinsic return type (overload type 0) expected any scalar or fixed i32 vector, but got <vscale x 4 x i32>
define <vscale x 4 x i32> @scalable(<vscale x 4 x float> %x) {
  %r = call <vscale x 4 x i32>
      @llvm.x86.cvtss2si.nxv4i32(<vscale x 4 x float> %x)
  ret <vscale x 4 x i32> %r
}

declare <vscale x 4 x i32>
    @llvm.x86.cvtss2si.nxv4i32(<vscale x 4 x float>)

;--- odd-width.ll
define <5 x i32> @odd_width(<5 x float> %x) {
  %r = call <5 x i32>
      @llvm.x86.cvtss2si.v5i32(<5 x float> %x)
  ret <5 x i32> %r
}

declare <5 x i32> @llvm.x86.cvtss2si.v5i32(<5 x float>)
