; RUN: llc < %s -mtriple=x86_64-pc-windows-msvc | FileCheck %s
declare double @llvm.fabs.f64(double)

; ===== Positive case =====
; The guarded fptosi should fold to a single CVTTSD2SI, with no
; ucomisd/cmov surviving.
; CHECK-LABEL: dtoi32:
; CHECK-NOT: cmov
; CHECK-NOT: ucomisd
; CHECK: cvttsd2si
; CHECK-NOT: cmov
; CHECK-NOT: ucomisd
define i32 @dtoi32(double %x) {
  %isnan = fcmp uno double %x, 0.0
  %abs   = call double @llvm.fabs.f64(double %x)
  %range = fcmp oge double %abs, 2147483648.0
  %bad   = or i1 %isnan, %range
  %conv  = fptosi double %x to i32
  %sel   = select i1 %bad, i32 -2147483648, i32 %conv
  ret i32 %sel
}

; ===== Negative case 1 =====
; Fallback is INT_MAX, not INT_MIN. Matcher requires isMinSignedConstant(LHS),
; so the fold must not fire. ucomisd must survive.
; CHECK-LABEL: wrong_fallback:
; CHECK: ucomisd
define i32 @wrong_fallback(double %x) {
  %isnan = fcmp uno double %x, 0.0
  %abs   = call double @llvm.fabs.f64(double %x)
  %range = fcmp oge double %abs, 2147483648.0
  %bad   = or i1 %isnan, %range
  %conv  = fptosi double %x to i32
  %sel   = select i1 %bad, i32 2147483647, i32 %conv
  ret i32 %sel
}

; ===== Negative case 2 =====
; Range constant is 2^30, not 2^31. The constant check in the matcher
; requires the exact 2^(N-1) value, so the fold must not fire.
; CHECK-LABEL: wrong_range_const:
; CHECK: ucomisd
define i32 @wrong_range_const(double %x) {
  %isnan = fcmp uno double %x, 0.0
  %abs   = call double @llvm.fabs.f64(double %x)
  %range = fcmp oge double %abs, 1073741824.0
  %bad   = or i1 %isnan, %range
  %conv  = fptosi double %x to i32
  %sel   = select i1 %bad, i32 -2147483648, i32 %conv
  ret i32 %sel
}

; ===== Negative case 3 =====
; Conversion is fptoui, not fptosi. The matcher only accepts
; ISD::FP_TO_SINT / X86ISD::CVTTS2SI, so the fold must not fire.
; CHECK-LABEL: unsigned_conv:
; CHECK: ucomisd
define i32 @unsigned_conv(double %x) {
  %isnan = fcmp uno double %x, 0.0
  %abs   = call double @llvm.fabs.f64(double %x)
  %range = fcmp oge double %abs, 2147483648.0
  %bad   = or i1 %isnan, %range
  %conv  = fptoui double %x to i32
  %sel   = select i1 %bad, i32 -2147483648, i32 %conv
  ret i32 %sel
}