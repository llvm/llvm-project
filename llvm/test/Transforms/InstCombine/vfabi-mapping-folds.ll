; RUN: opt -passes='default<O2>' -S < %s | FileCheck %s

; Calls carrying a VFABI mapping must stay library calls through the whole
; optimization pipeline, otherwise the vectorizer cannot use the vector
; variant. Each function below would be folded into an intrinsic or another
; library call otherwise.

declare double @acos(double) #0
declare double @ceil(double) #0
declare double @cos(double) #0
declare double @exp(double) #0
declare double @exp2(double) #0
declare double @fabs(double) #0
declare double @fmin(double, double) #0
declare double @log(double) #0
declare double @pow(double, double) #0
declare double @scalbn(double, i32) #0
declare double @sin(double) #0
declare double @sqrt(double) #0
declare float @sqrtf(float) #0

define double @mapped_sin(double %x) {
; CHECK-LABEL: @mapped_sin(
; CHECK: call double @sin(
  %r = call double @sin(double %x) #1
  ret double %r
}

define double @mapped_cos(double %x) {
; CHECK-LABEL: @mapped_cos(
; CHECK: call double @cos(
  %r = call double @cos(double %x) #2
  ret double %r
}

define double @mapped_log(double %x) {
; CHECK-LABEL: @mapped_log(
; CHECK: call double @log(
  %r = call double @log(double %x) #3
  ret double %r
}

define double @mapped_pow(double %x, double %y) {
; CHECK-LABEL: @mapped_pow(
; CHECK: call double @pow(
  %r = call double @pow(double %x, double %y) #4
  ret double %r
}

define double @mapped_exp2(double %x) {
; CHECK-LABEL: @mapped_exp2(
; CHECK: call double @exp2(
  %r = call double @exp2(double %x) #5
  ret double %r
}

define double @mapped_sqrt(double %x) {
; CHECK-LABEL: @mapped_sqrt(
; CHECK: call double @sqrt(
  %r = call double @sqrt(double %x) #6
  ret double %r
}

define float @mapped_sqrtf(float %x) {
; CHECK-LABEL: @mapped_sqrtf(
; CHECK: call float @sqrtf(
  %r = call float @sqrtf(float %x) #7
  ret float %r
}

define double @mapped_fmin(double %x, double %y) {
; CHECK-LABEL: @mapped_fmin(
; CHECK: call double @fmin(
  %r = call double @fmin(double %x, double %y) #8
  ret double %r
}

define double @mapped_scalbn(double %x, i32 %n) {
; CHECK-LABEL: @mapped_scalbn(
; CHECK: call double @scalbn(
  %r = call double @scalbn(double %x, i32 %n) #9
  ret double %r
}

define double @mapped_acos(double %x) {
; CHECK-LABEL: @mapped_acos(
; CHECK: call double @acos(
  %r = call double @acos(double %x) #10
  ret double %r
}

define double @mapped_fabs(double %x) {
; CHECK-LABEL: @mapped_fabs(
; CHECK: call double @fabs(
  %r = call double @fabs(double %x) #11
  ret double %r
}

define double @mapped_ceil(double %x) {
; CHECK-LABEL: @mapped_ceil(
; CHECK: call double @ceil(
  %r = call double @ceil(double %x) #12
  ret double %r
}

define double @mapped_exp(double %x) {
; CHECK-LABEL: @mapped_exp(
; CHECK: call double @exp(
  %r = call double @exp(double %x) #13
  ret double %r
}

; Every mapped call keeps its mapping attribute.
; CHECK-COUNT-13: attributes #{{[0-9]+}} = { {{.*}}"vector-function-abi-variant"=

attributes #0 = { memory(none) }
attributes #1 = { "vector-function-abi-variant"="_ZGV_LLVM_N2v_sin(sin_vector)" }
attributes #2 = { "vector-function-abi-variant"="_ZGV_LLVM_N2v_cos(cos_vector)" }
attributes #3 = { "vector-function-abi-variant"="_ZGV_LLVM_N2v_log(log_vector)" }
attributes #4 = { "vector-function-abi-variant"="_ZGV_LLVM_N2vv_pow(pow_vector)" }
attributes #5 = { "vector-function-abi-variant"="_ZGV_LLVM_N2v_exp2(exp2_vector)" }
attributes #6 = { "vector-function-abi-variant"="_ZGV_LLVM_N2v_sqrt(sqrt_vector)" }
attributes #7 = { "vector-function-abi-variant"="_ZGV_LLVM_N4v_sqrtf(sqrtf_vector)" }
attributes #8 = { "vector-function-abi-variant"="_ZGV_LLVM_N2vv_fmin(fmin_vector)" }
attributes #9 = { "vector-function-abi-variant"="_ZGV_LLVM_N2vv_scalbn(scalbn_vector)" }
attributes #10 = { "vector-function-abi-variant"="_ZGV_LLVM_N2v_acos(acos_vector)" }
attributes #11 = { "vector-function-abi-variant"="_ZGV_LLVM_N2v_fabs(fabs_vector)" }
attributes #12 = { "vector-function-abi-variant"="_ZGV_LLVM_N2v_ceil(ceil_vector)" }
attributes #13 = { "vector-function-abi-variant"="_ZGV_LLVM_N2v_exp(exp_vector)" }
