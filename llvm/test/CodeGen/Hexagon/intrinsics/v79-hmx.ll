; RUN: llc -march=hexagon -mcpu=hexagonv79 -mattr=+hmx < %s | FileCheck %s

; Test that the compiler generates code for the HMX intrinsics added in
; v79.

; Activation loads of 8-bit floats.
; CHECK-LABEL: act_f8:
; CHECK: activation.f8 = mxmem(r0,r1)
; CHECK-NEXT: weight.f8 = mxmem(r2,r3)
; CHECK: activation.f8 = mxmem(r0,r1):deep
; CHECK-NEXT: weight.f8 = mxmem(r2,r3)
; CHECK: activation.f8 = mxmem(r0,r1):above
; CHECK-NEXT: weight.f8 = mxmem(r2,r3)
; CHECK: activation.f8 = mxmem(r0,r1):dilate
; CHECK-NEXT: weight.f8 = mxmem(r2,r3)
; CHECK: activation.f8 = mxmem(r0,r1):single
; CHECK-NEXT: weight.f8 = mxmem(r2,r3)
define void @act_f8(i32 %a, i32 %b, i32 %c, i32 %d) #0 {
entry:
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.f8(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.f8(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.sm.act.f8(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.f8(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmemu.blk.sm.act.f8(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.f8(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmemd.blk.sm.act.f8(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.f8(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmems.blk.sm.act.f8(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.f8(i32 %c, i32 %d)
  ret void
}

; Weight loads of 8-bit floats.
; CHECK-LABEL: wei_f8:
; CHECK: activation.f8 = mxmem(r0,r1)
; CHECK-NEXT: weight.f8 = mxmem(r2,r3):after
; CHECK: activation.f8 = mxmem(r0,r1)
; CHECK-NEXT: weight.f8 = mxmem(r2,r3):dilate
; CHECK: activation.f8 = mxmem(r0,r1)
; CHECK-NEXT: weight.f8 = mxmem(r2,r3):deep
; CHECK: activation.f8 = mxmem(r0,r1)
; CHECK-NEXT: weight.f8 = mxmem(r2,r3):drop
; CHECK: activation.f8 = mxmem(r0,r1)
; CHECK-NEXT: weight.f8 = mxmem(r2,r3):single
define void @wei_f8(i32 %a, i32 %b, i32 %c, i32 %d) #0 {
entry:
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.f8(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmema.wei.f8(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.f8(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdi.wei.f8(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.f8(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdp.wei.f8(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.f8(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdr.wei.f8(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.f8(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmems.wei.f8(i32 %c, i32 %d)
  ret void
}

; Conversion result stores, deep.
; CHECK-LABEL: mxmem_cvt_deep:
; CHECK: mxmem(r0,r1):deep = cvt
; CHECK: mxmem(r0,r1):cm:deep = cvt
define void @mxmem_cvt_deep(ptr %p, i32 %a) #0 {
entry:
  call void @llvm.hexagon.M8.mxmem.deep(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxmem.cm.deep(ptr %p, i32 %a)
  ret void
}

declare void @llvm.hexagon.M8.mxmem.blk.sm.act.f8(i32, i32)
declare void @llvm.hexagon.M8.mxmem.cm.deep(ptr, i32)
declare void @llvm.hexagon.M8.mxmem.deep(ptr, i32)
declare void @llvm.hexagon.M8.mxmem.sm.act.f8(i32, i32)
declare void @llvm.hexagon.M8.mxmem.wei.f8(i32, i32)
declare void @llvm.hexagon.M8.mxmema.wei.f8(i32, i32)
declare void @llvm.hexagon.M8.mxmemd.blk.sm.act.f8(i32, i32)
declare void @llvm.hexagon.M8.mxmemdi.wei.f8(i32, i32)
declare void @llvm.hexagon.M8.mxmemdp.wei.f8(i32, i32)
declare void @llvm.hexagon.M8.mxmemdr.wei.f8(i32, i32)
declare void @llvm.hexagon.M8.mxmems.blk.sm.act.f8(i32, i32)
declare void @llvm.hexagon.M8.mxmems.wei.f8(i32, i32)
declare void @llvm.hexagon.M8.mxmemu.blk.sm.act.f8(i32, i32)

attributes #0 = { nounwind }
