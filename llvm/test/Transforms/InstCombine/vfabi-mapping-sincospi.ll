; RUN: opt -passes=instcombine -S -mtriple=x86_64-apple-macosx10.9 < %s | FileCheck %s
; REQUIRES: x86-registered-target

; Combining sinpi/cospi into __sincospi_stret must not consume a call that
; carries a VFABI mapping, since the extractvalue replacement would drop it.

declare double @__sinpi(double) #0
declare double @__cospi(double) #0

define void @mapped_cospi(double %x, ptr %ps, ptr %pc) {
; CHECK-LABEL: @mapped_cospi(
; CHECK: call double @__sinpi(double %x)
; CHECK: call double @__cospi(double %x) #[[ATTR:[0-9]+]]
; CHECK-NOT: __sincospi_stret
  %s = call double @__sinpi(double %x)
  %c = call double @__cospi(double %x) #1
  store double %s, ptr %ps
  store double %c, ptr %pc
  ret void
}

; Without a mapping the pair is combined as usual.
define void @plain_sincospi(double %x, ptr %ps, ptr %pc) {
; CHECK-LABEL: @plain_sincospi(
; CHECK: call { double, double } @__sincospi_stret(double %x)
  %s = call double @__sinpi(double %x)
  %c = call double @__cospi(double %x)
  store double %s, ptr %ps
  store double %c, ptr %pc
  ret void
}

; CHECK-DAG: attributes #[[ATTR]] = { {{.*}}"vector-function-abi-variant"="_ZGV_LLVM_N2v___cospi

attributes #0 = { readnone nounwind }
attributes #1 = { "vector-function-abi-variant"="_ZGV_LLVM_N2v___cospi(cospi_vector)" }
