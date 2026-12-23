; RUN: opt -passes=instcombine -S < %s | FileCheck %s

; Folds that would replace a mapped call with an intrinsic or another library
; call are blocked, but the mapping is preserved when the fold rewrites the
; call to the same function, and call-eliminating folds still apply.

declare double @exp(double) #0
declare double @exp2(double) #0
declare double @pow(double, double) #0
declare double @sqrt(double) #0

; pow(exp(x), y) -> exp(x * y): the base exp call is mapped, so the new exp
; call keeps the mapping instead of becoming llvm.exp.
define double @nested_exp_mapped(double %x, double %y) {
; CHECK-LABEL: @nested_exp_mapped(
; CHECK: %[[MUL:.+]] = fmul fast double %x, %y
; CHECK: %[[EXP:.+]] = call fast double @exp(double %[[MUL]]) #[[EXP_ATTR:[0-9]+]]
; CHECK-NEXT: ret double %[[EXP]]
  %e = call fast double @exp(double %x) #1
  %r = call fast double @pow(double %e, double %y)
  ret double %r
}

; Neither x nor exp(x) is zero. The product can be zero, and exp(x * y)
; can underflow. Only the mapping of the remaining call survives.
define double @both_mapped(double %x, double %y) {
; CHECK-LABEL: @both_mapped(
; CHECK-NEXT: %[[MUL:.+]] = fmul fast double %x, %y
; CHECK-NEXT: %[[EXP:.+]] = call fast double @exp(double %[[MUL]]) #[[EXP_ATTR]]
; CHECK-NEXT: ret double %[[EXP]]
  %e = call fast nofpclass(zero) double @exp(double nofpclass(zero) %x) #1
  %r = call fast double @pow(double %e, double %y) #2
  ret double %r
}

define double @both_mapped_exp2(double %x, double %y) {
; CHECK-LABEL: @both_mapped_exp2(
; CHECK-NEXT: %[[MUL:.+]] = fmul fast double %x, %y
; CHECK-NEXT: %[[EXP:.+]] = call fast double @exp2(double %[[MUL]]) #[[EXP2_ATTR:[0-9]+]]
; CHECK-NEXT: ret double %[[EXP]]
  %e = call fast nofpclass(zero) double @exp2(double nofpclass(zero) %x) #4
  %r = call fast double @pow(double %e, double %y) #2
  ret double %r
}

; An unmapped exp cannot replace a mapped pow.
define double @only_pow_mapped(double %x, double %y) {
; CHECK-LABEL: @only_pow_mapped(
; CHECK: call fast double @pow(double %{{.+}}, double %y) #[[POW_ATTR:[0-9]+]]
  %e = call fast double @exp(double %x)
  %r = call fast double @pow(double %e, double %y) #2
  ret double %r
}

define double @constant_base_mapped(double %x) {
; CHECK-LABEL: @constant_base_mapped(
; CHECK: call fast double @pow(double 2.000000e+00, double %x) #[[POW_ATTR]]
  %r = call fast double @pow(double 2.0, double %x) #2
  ret double %r
}

; Without a mapping the base folds to the intrinsic as usual.
define double @nested_exp_plain(double %x, double %y) {
; CHECK-LABEL: @nested_exp_plain(
; CHECK: call fast double @llvm.exp.f64(
  %e = call fast double @exp(double %x)
  %r = call fast double @pow(double %e, double %y)
  ret double %r
}

; pow(x, itofp(y)) -> powi is blocked for a mapped call.
define double @pow_itofp_mapped(double %x, i32 %y) {
; CHECK-LABEL: @pow_itofp_mapped(
; CHECK: call afn double @pow(double %x, double %{{.+}}) #[[POW_ATTR]]
  %c = sitofp i32 %y to double
  %r = call afn double @pow(double %x, double %c) #2
  ret double %r
}

define double @pow_itofp_plain(double %x, i32 %y) {
; CHECK-LABEL: @pow_itofp_plain(
; CHECK: call afn double @llvm.powi.f64.i32(
  %c = sitofp i32 %y to double
  %r = call afn double @pow(double %x, double %c)
  ret double %r
}

; sqrt((x * x) * y) -> fabs(x) * sqrt(y) leaves an unmapped sqrt, so it is
; blocked for a mapped call.
define double @sqrt_mul_mapped(double %x, double %y) {
; CHECK-LABEL: @sqrt_mul_mapped(
; CHECK: call fast double @sqrt(double %{{.+}}) #[[SQRT_ATTR:[0-9]+]]
  %m = fmul fast double %x, %x
  %m2 = fmul fast double %m, %y
  %r = call fast double @sqrt(double %m2) #3
  ret double %r
}

define double @sqrt_mul_plain(double %x, double %y) {
; CHECK-LABEL: @sqrt_mul_plain(
; CHECK: call fast double @llvm.fabs.f64(
; CHECK: call fast double @llvm.sqrt.f64(
  %m = fmul fast double %x, %x
  %m2 = fmul fast double %m, %y
  %r = call fast double @sqrt(double %m2)
  ret double %r
}

; sqrt(x * x) -> fabs(x) eliminates the call, so it still applies.
define double @sqrt_square_mapped(double %x) {
; CHECK-LABEL: @sqrt_square_mapped(
; CHECK: call fast double @llvm.fabs.f64(double %x)
; CHECK-NOT: call{{.*}}@sqrt(
  %m = fmul fast double %x, %x
  %r = call fast double @sqrt(double %m) #3
  ret double %r
}

; pow(x, 0.5) with no errno becomes llvm.sqrt (vectorizable), still allowed.
define double @pow_half_noerrno_mapped(double %x) {
; CHECK-LABEL: @pow_half_noerrno_mapped(
; CHECK: call double @llvm.sqrt.f64(double %x)
; CHECK-NOT: call{{.*}}@pow(
  %r = call double @pow(double %x, double 0.5) #2
  ret double %r
}

; CHECK-DAG: attributes #[[EXP_ATTR]] = { {{.*}}"vector-function-abi-variant"="_ZGV_LLVM_N2v_exp(exp_vector)"
; CHECK-DAG: attributes #[[EXP2_ATTR]] = { {{.*}}"vector-function-abi-variant"="_ZGV_LLVM_N2v_exp2(exp2_vector)"
; CHECK-DAG: attributes #[[POW_ATTR]] = { {{.*}}"vector-function-abi-variant"="_ZGV_LLVM_N2vv_pow
; CHECK-DAG: attributes #[[SQRT_ATTR]] = { {{.*}}"vector-function-abi-variant"="_ZGV_LLVM_N2v_sqrt

attributes #0 = { memory(none) }
attributes #1 = { "vector-function-abi-variant"="_ZGV_LLVM_N2v_exp(exp_vector)" }
attributes #2 = { "vector-function-abi-variant"="_ZGV_LLVM_N2vv_pow(pow_vector)" }
attributes #3 = { "vector-function-abi-variant"="_ZGV_LLVM_N2v_sqrt(sqrt_vector)" }
attributes #4 = { "vector-function-abi-variant"="_ZGV_LLVM_N2v_exp2(exp2_vector)" }
