; RUN: opt -passes=instcombine -S < %s | FileCheck %s

; Call-eliminating folds must still apply to calls carrying a VFABI mapping:
; the call is replaced by instructions or a constant, so the mapping is not
; needed afterwards. Only folds that would keep a call (to an intrinsic or to
; another library function) are blocked, see vfabi-mapping-folds.ll.

declare double @pow(double, double) #0
declare double @fmod(double, double) #0

define double @mapped_pow_zero(double %x) {
; CHECK-LABEL: @mapped_pow_zero(
; CHECK-NEXT: ret double 1.0
  %r = call double @pow(double %x, double 0.0) #1
  ret double %r
}

define double @mapped_pow_one_base(double %x) {
; CHECK-LABEL: @mapped_pow_one_base(
; CHECK-NEXT: ret double 1.0
  %r = call double @pow(double 1.0, double %x) #1
  ret double %r
}

define double @mapped_pow_exp_one(double %x) {
; CHECK-LABEL: @mapped_pow_exp_one(
; CHECK-NEXT: ret double %x
  %r = call double @pow(double %x, double 1.0) #1
  ret double %r
}

define double @mapped_pow_square(double %x) {
; CHECK-LABEL: @mapped_pow_square(
; CHECK-NEXT: %[[SQ:.+]] = fmul double %x, %x
; CHECK-NEXT: ret double %[[SQ]]
  %r = call double @pow(double %x, double 2.0) #1
  ret double %r
}

define double @mapped_fmod(double %x, double %y) {
; CHECK-LABEL: @mapped_fmod(
; CHECK-NEXT: %[[REM:.+]] = frem fast double %x, %y
; CHECK-NEXT: ret double %[[REM]]
  %r = call fast double @fmod(double %x, double %y) #2
  ret double %r
}

attributes #0 = { memory(none) }
attributes #1 = { "vector-function-abi-variant"="_ZGV_LLVM_N2vv_pow(pow_vector)" }
attributes #2 = { "vector-function-abi-variant"="_ZGV_LLVM_N2vv_fmod(fmod_vector)" }
