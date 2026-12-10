; RUN: llc -march=hexagon -mcpu=hexagonv83 -mattr=+hmx < %s | FileCheck %s

; Test that the compiler generates code for the HMX intrinsics added in
; v83.

; Accumulator conversions to unsigned halfwords, 2x1, scaled.
; CHECK-LABEL: cvt_rs_uh_2x1_sc:
; CHECK: cvt.uh = acc(r0):2x1:sc0
; CHECK: cvt.uh = acc(r0):2x1:sc1
define void @cvt_rs_uh_2x1_sc(i32 %a) #0 {
entry:
  call void @llvm.hexagon.M8.cvt.rs.uh.2x1.sc0(i32 %a)
  call void @llvm.hexagon.M8.cvt.rs.uh.2x1.sc1(i32 %a)
  ret void
}

declare void @llvm.hexagon.M8.cvt.rs.uh.2x1.sc0(i32)
declare void @llvm.hexagon.M8.cvt.rs.uh.2x1.sc1(i32)

attributes #0 = { nounwind }
