; RUN: llc -march=hexagon -mcpu=hexagonv69 -mattr=+hmx < %s | FileCheck %s

; Test that the compiler generates code for the HMX intrinsics added in
; v69.

; Accumulator conversions to unsigned halfwords, 2x2.
; CHECK-LABEL: mxcvt_uh2x2:
; CHECK: mxmem(r0,r1):after.uh = acc:2x2
; CHECK: mxmem(r0,r1):after:retain.uh = acc:2x2
; CHECK: mxmem(r0,r1):after:sat.uh = acc:2x2
; CHECK: mxmem(r0,r1):after:retain:sat.uh = acc:2x2
; CHECK: mxmem(r0,r1):before.uh = acc:2x2
; CHECK: mxmem(r0,r1):before:retain.uh = acc:2x2
; CHECK: mxmem(r0,r1):before:sat.uh = acc:2x2
; CHECK: mxmem(r0,r1):before:retain:sat.uh = acc:2x2
define void @mxcvt_uh2x2(ptr %p, i32 %a) #0 {
entry:
  call void @llvm.hexagon.M8.mxcvta.uh2x2(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvta.uh2x2.r(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvta.sat.uh2x2(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvta.sat.uh2x2.r(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtb.uh2x2(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtb.uh2x2.r(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtb.sat.uh2x2(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtb.sat.uh2x2.r(ptr %p, i32 %a)
  ret void
}

declare void @llvm.hexagon.M8.mxcvta.sat.uh2x2(ptr, i32)
declare void @llvm.hexagon.M8.mxcvta.sat.uh2x2.r(ptr, i32)
declare void @llvm.hexagon.M8.mxcvta.uh2x2(ptr, i32)
declare void @llvm.hexagon.M8.mxcvta.uh2x2.r(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtb.sat.uh2x2(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtb.sat.uh2x2.r(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtb.uh2x2(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtb.uh2x2.r(ptr, i32)

attributes #0 = { nounwind }
