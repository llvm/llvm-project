; RUN: opt -S -passes=instcombine < %s | FileCheck %s --check-prefixes=CHECK,ENABLED
; RUN: opt -S -passes=instcombine -instcombine-fmul-demanded-fpclass=false < %s | FileCheck %s --check-prefixes=CHECK,DISABLED

; Test that the demanded-FP-class simplification of fmul can be turned off with
; -instcombine-fmul-demanded-fpclass=false.

define half @mul_zero_nnan(half %x) {
; CHECK-LABEL: @mul_zero_nnan(
; ENABLED-NEXT:    [[R:%.*]] = call nnan half @llvm.copysign.f16(half 0.000000e+00, half [[X:%.*]])
; DISABLED-NEXT:   [[R:%.*]] = fmul nnan half [[X:%.*]], 0.000000e+00
; CHECK-NEXT:      ret half [[R]]
;
  %r = fmul nnan half %x, 0.0
  ret half %r
}
