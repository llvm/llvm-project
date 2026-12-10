; RUN: llc -march=hexagon -mcpu=hexagonv73 -mattr=+hmx < %s | FileCheck %s

; Test that the compiler generates code for the HMX intrinsics.

; CHECK-LABEL: M8_cvt_rs_hf:
; CHECK: cvt.hf = acc(r0)
define void @M8_cvt_rs_hf(i32 %a) #0 {
entry:
  call void @llvm.hexagon.M8.cvt.rs.hf(i32 %a)
  ret void
}
declare void @llvm.hexagon.M8.cvt.rs.hf(i32)

; CHECK-LABEL: M8_mxmem:
; CHECK: mxmem(r0,r1) = cvt
define void @M8_mxmem(ptr %a, i32 %b) #0 {
entry:
  call void @llvm.hexagon.M8.mxmem(ptr %a, i32 %b)
  ret void
}
declare void @llvm.hexagon.M8.mxmem(ptr, i32)

; Accumulator conversions.
; CHECK-LABEL: cvt_rs:
; CHECK: cvt.ub = acc(r0)
; CHECK: cvt.ub = acc(r0):sc0
; CHECK: cvt.ub = acc(r0):sc1
; CHECK: cvt.uh = acc(r0):2x1
; CHECK: cvt.uh = acc(r0):2x2
define void @cvt_rs(i32 %a) #0 {
entry:
  call void @llvm.hexagon.M8.cvt.rs.ub(i32 %a)
  call void @llvm.hexagon.M8.cvt.rs.ub.sc0(i32 %a)
  call void @llvm.hexagon.M8.cvt.rs.ub.sc1(i32 %a)
  call void @llvm.hexagon.M8.cvt.rs.uh.2x1(i32 %a)
  call void @llvm.hexagon.M8.cvt.rs.uh.2x2(i32 %a)
  ret void
}

; Conversion result stores.
; CHECK-LABEL: mxmem_cvt:
; CHECK: mxmem(r0,r1):2x2 = cvt
; CHECK: mxmem(r0,r1):cm = cvt
define void @mxmem_cvt(ptr %p, i32 %a) #0 {
entry:
  call void @llvm.hexagon.M8.mxmem.2x2(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxmem.cm(ptr %p, i32 %a)
  ret void
}

; Weight loads of type n, 2x.
; CHECK-LABEL: wei_n_2x:
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.n = mxmem(r2,r3):2x
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.n = mxmem(r2,r3):2x:after
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.n = mxmem(r2,r3):2x:dilate
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.n = mxmem(r2,r3):2x:deep
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.n = mxmem(r2,r3):2x:drop
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.n = mxmem(r2,r3):2x:single
define void @wei_n_2x(i32 %a, i32 %b, i32 %c, i32 %d) #0 {
entry:
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.n.2x(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmema.wei.n.2x(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdi.wei.n.2x(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdp.wei.n.2x(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdr.wei.n.2x(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmems.wei.n.2x(i32 %c, i32 %d)
  ret void
}

declare void @llvm.hexagon.M8.cvt.rs.ub(i32)
declare void @llvm.hexagon.M8.cvt.rs.ub.sc0(i32)
declare void @llvm.hexagon.M8.cvt.rs.ub.sc1(i32)
declare void @llvm.hexagon.M8.cvt.rs.uh.2x1(i32)
declare void @llvm.hexagon.M8.cvt.rs.uh.2x2(i32)
declare void @llvm.hexagon.M8.mxmem.2x2(ptr, i32)
declare void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32, i32)
declare void @llvm.hexagon.M8.mxmem.cm(ptr, i32)
declare void @llvm.hexagon.M8.mxmem.wei.n.2x(i32, i32)
declare void @llvm.hexagon.M8.mxmema.wei.n.2x(i32, i32)
declare void @llvm.hexagon.M8.mxmemdi.wei.n.2x(i32, i32)
declare void @llvm.hexagon.M8.mxmemdp.wei.n.2x(i32, i32)
declare void @llvm.hexagon.M8.mxmemdr.wei.n.2x(i32, i32)
declare void @llvm.hexagon.M8.mxmems.wei.n.2x(i32, i32)

attributes #0 = { nounwind }
