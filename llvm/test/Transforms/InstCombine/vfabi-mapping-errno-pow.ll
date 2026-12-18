; RUN: opt -passes=instcombine -S < %s | FileCheck %s

; With errno semantics the pow -> sqrt fold emits a sqrt libcall, which would
; replace a mapped call the vectorizer can use with an unmapped one, so it is
; blocked. The callee has no memory(none) here, modeling -fmath-errno.

declare double @pow(double, double)

define double @pow_half_errno_mapped(double %x) {
; CHECK-LABEL: @pow_half_errno_mapped(
; CHECK: call ninf double @pow(double %x, double 5.000000e-01) #[[ATTR:[0-9]+]]
; CHECK-NOT: call{{.*}}@sqrt(
  %r = call ninf double @pow(double %x, double 0.5) #0
  ret double %r
}

define double @pow_frac_errno_mapped(double %x) {
; CHECK-LABEL: @pow_frac_errno_mapped(
; CHECK: call ninf afn double @pow(double %x, double 2.500000e+00) #[[ATTR]]
; CHECK-NOT: call{{.*}}@sqrt(
  %r = call afn ninf double @pow(double %x, double 2.5) #0
  ret double %r
}

; CHECK-DAG: attributes #[[ATTR]] = { {{.*}}"vector-function-abi-variant"="_ZGV_LLVM_N2vv_pow

attributes #0 = { "vector-function-abi-variant"="_ZGV_LLVM_N2vv_pow(pow_vector)" }
