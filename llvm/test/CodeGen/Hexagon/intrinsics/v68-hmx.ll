; RUN: llc -march=hexagon -mcpu=hexagonv68 -mattr=+hmx < %s | FileCheck %s

; Test that the compiler generates code for the HMX intrinsics.

; CHECK-LABEL: M8_mxclracc_hf:
; CHECK: mxclracc.hf
define void @M8_mxclracc_hf() #0 {
entry:
  call void @llvm.hexagon.M8.mxclracc.hf()
  ret void
}
declare void @llvm.hexagon.M8.mxclracc.hf()

; CHECK-LABEL: M8_mxmem2_bias:
; CHECK: bias = mxmem2(r0)
define void @M8_mxmem2_bias(ptr %a) #0 {
entry:
  call void @llvm.hexagon.M8.mxmem2.bias(ptr %a)
  ret void
}
declare void @llvm.hexagon.M8.mxmem2.bias(ptr)

; CHECK-LABEL: M8_mxmem2_st_bias:
; CHECK: mxmem2(r0) = bias
define void @M8_mxmem2_st_bias(ptr %a) #0 {
entry:
  call void @llvm.hexagon.M8.mxmem2.st.bias(ptr %a)
  ret void
}
declare void @llvm.hexagon.M8.mxmem2.st.bias(ptr)

; CHECK-LABEL: M8_mxmem_blk_sm_act_hf_M8_mxmem_wei_hf:
; CHECK: activation.hf = mxmem(r0,r1)
; CHECK-NEXT: weight.hf = mxmem(r2,r3)
define void @M8_mxmem_blk_sm_act_hf_M8_mxmem_wei_hf(i32 %a, i32 %b, i32 %c, i32 %d) #0 {
entry:
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.hf(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.hf(i32 %c, i32 %d)
  ret void
}

; CHECK-LABEL: M8_mxmem_sm_act_hf_M8_mxmem_wei_hf:
; CHECK: activation.hf = mxmem(r0,r1):deep
; CHECK-NEXT: weight.hf = mxmem(r2,r3)
define void @M8_mxmem_sm_act_hf_M8_mxmem_wei_hf(i32 %a, i32 %b, i32 %c, i32 %d) #0 {
entry:
  call void @llvm.hexagon.M8.mxmem.sm.act.hf(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.hf(i32 %c, i32 %d)
  ret void
}

; CHECK-LABEL: M8_mxmems_blk_sm_act_hf_M8_mxmemdp_wei_hf:
; CHECK: activation.hf = mxmem(r0,r1):single
; CHECK-NEXT: weight.hf = mxmem(r2,r3):deep
define void @M8_mxmems_blk_sm_act_hf_M8_mxmemdp_wei_hf(i32 %a, i32 %b, i32 %c, i32 %d) #0 {
entry:
  call void @llvm.hexagon.M8.mxmems.blk.sm.act.hf(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdp.wei.hf(i32 %c, i32 %d)
  ret void
}

declare void @llvm.hexagon.M8.mxmem.blk.sm.act.hf(i32, i32)
declare void @llvm.hexagon.M8.mxmem.sm.act.hf(i32, i32)
declare void @llvm.hexagon.M8.mxmems.blk.sm.act.hf(i32, i32)
declare void @llvm.hexagon.M8.mxmem.wei.hf(i32, i32)
declare void @llvm.hexagon.M8.mxmemdp.wei.hf(i32, i32)

; Accumulator operations.
; CHECK-LABEL: acc_ops:
; CHECK: mxclracc
; CHECK: mxswapacc
; CHECK: mxswapacc.hf
define void @acc_ops() #0 {
entry:
  call void @llvm.hexagon.M8.mxclracc()
  call void @llvm.hexagon.M8.mxswap()
  call void @llvm.hexagon.M8.mxswap.hf()
  ret void
}

; Bias load and store.
; CHECK-LABEL: bias:
; CHECK: bias = mxmem(r0)
; CHECK: mxmem(r0) = bias
define void @bias(ptr %p) #0 {
entry:
  call void @llvm.hexagon.M8.mxmem.bias(ptr %p)
  call void @llvm.hexagon.M8.mxmem.st.bias(ptr %p)
  ret void
}

; Accumulator conversions to unsigned bytes.
; CHECK-LABEL: mxcvt_ub:
; CHECK: mxmem(r0,r1):before.ub = acc
; CHECK: mxmem(r0,r1):before:retain.ub = acc
; CHECK: mxmem(r0,r1):before:sat.ub = acc
; CHECK: mxmem(r0,r1):before:retain:sat.ub = acc
; CHECK: mxmem(r0,r1):before:cm.ub = acc
; CHECK: mxmem(r0,r1):before:retain:cm.ub = acc
; CHECK: mxmem(r0,r1):before:cm:sat.ub = acc
; CHECK: mxmem(r0,r1):before:retain:cm:sat.ub = acc
; CHECK: mxmem(r0,r1):after.ub = acc
; CHECK: mxmem(r0,r1):after:retain.ub = acc
; CHECK: mxmem(r0,r1):after:sat.ub = acc
; CHECK: mxmem(r0,r1):after:retain:sat.ub = acc
; CHECK: mxmem(r0,r1):after:cm.ub = acc
; CHECK: mxmem(r0,r1):after:retain:cm.ub = acc
; CHECK: mxmem(r0,r1):after:cm:sat.ub = acc
; CHECK: mxmem(r0,r1):after:retain:cm:sat.ub = acc
define void @mxcvt_ub(ptr %p, i32 %a) #0 {
entry:
  call void @llvm.hexagon.M8.mxcvtl.ub(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtl.ub.r(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtl.sat.ub(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtl.sat.ub.r(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtl.dm.ub(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtl.dm.ub.r(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtl.dm.sat.ub(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtl.dm.sat.ub.r(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtr.ub(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtr.ub.r(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtr.sat.ub(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtr.sat.ub.r(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtr.dm.ub(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtr.dm.ub.r(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtr.dm.sat.ub(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtr.dm.sat.ub.r(ptr %p, i32 %a)
  ret void
}

; Accumulator conversions to half floats.
; CHECK-LABEL: mxcvt_hf:
; CHECK: mxmem(r0,r1):before.hf = acc
; CHECK: mxmem(r0,r1):before:retain.hf = acc
; CHECK: mxmem(r0,r1):before:pos.hf = acc
; CHECK: mxmem(r0,r1):before:retain:pos.hf = acc
; CHECK: mxmem(r0,r1):after.hf = acc
; CHECK: mxmem(r0,r1):after:retain.hf = acc
; CHECK: mxmem(r0,r1):after:pos.hf = acc
; CHECK: mxmem(r0,r1):after:retain:pos.hf = acc
define void @mxcvt_hf(ptr %p, i32 %a) #0 {
entry:
  call void @llvm.hexagon.M8.mxcvtl.sat.hf(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtl.sat.hf.r(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtl.sat.pos.hf(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtl.sat.pos.hf.r(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtr.sat.hf(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtr.sat.hf.r(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtr.sat.pos.hf(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtr.sat.pos.hf.r(ptr %p, i32 %a)
  ret void
}

; Accumulator conversions to unsigned halfwords, 2x1.
; CHECK-LABEL: mxcvt_uh:
; CHECK: mxmem(r0,r1):after.uh = acc:2x1
; CHECK: mxmem(r0,r1):after:retain.uh = acc:2x1
; CHECK: mxmem(r0,r1):after:sat.uh = acc:2x1
; CHECK: mxmem(r0,r1):after:retain:sat.uh = acc:2x1
; CHECK: mxmem(r0,r1):before.uh = acc:2x1
; CHECK: mxmem(r0,r1):before:retain.uh = acc:2x1
; CHECK: mxmem(r0,r1):before:sat.uh = acc:2x1
; CHECK: mxmem(r0,r1):before:retain:sat.uh = acc:2x1
define void @mxcvt_uh(ptr %p, i32 %a) #0 {
entry:
  call void @llvm.hexagon.M8.mxcvta.uh(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvta.uh.r(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvta.sat.uh(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvta.sat.uh.r(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtb.uh(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtb.uh.r(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtb.sat.uh(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxcvtb.sat.uh.r(ptr %p, i32 %a)
  ret void
}

; Activation loads of unsigned bytes.
; CHECK-LABEL: act_ub:
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.sc = mxmem(r2,r3)
; CHECK: activation.ub = mxmem(r0,r1):cm
; CHECK-NEXT: weight.sc = mxmem(r2,r3)
; CHECK: activation.ub = mxmem(r0,r1):deep
; CHECK-NEXT: weight.sc = mxmem(r2,r3)
; CHECK: activation.ub = mxmem(r0,r1):deep:cm
; CHECK-NEXT: weight.sc = mxmem(r2,r3)
; CHECK: activation.ub = mxmem(r0,r1):above
; CHECK-NEXT: weight.sc = mxmem(r2,r3)
; CHECK: activation.ub = mxmem(r0,r1):above:cm
; CHECK-NEXT: weight.sc = mxmem(r2,r3)
; CHECK: activation.ub = mxmem(r0,r1):dilate
; CHECK-NEXT: weight.sc = mxmem(r2,r3)
; CHECK: activation.ub = mxmem(r0,r1):dilate:cm
; CHECK-NEXT: weight.sc = mxmem(r2,r3)
; CHECK: activation.ub = mxmem(r0,r1):single
; CHECK-NEXT: weight.sc = mxmem(r2,r3)
; CHECK: activation.ub = mxmem(r0,r1):single:cm
; CHECK-NEXT: weight.sc = mxmem(r2,r3)
define void @act_ub(i32 %a, i32 %b, i32 %c, i32 %d) #0 {
entry:
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.sc(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.dm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.sc(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.sc(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.dm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.sc(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmemu.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.sc(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmemu.blk.dm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.sc(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmemd.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.sc(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmemd.blk.dm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.sc(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmems.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.sc(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmems.blk.dm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.sc(i32 %c, i32 %d)
  ret void
}

; Activation loads of half floats.
; CHECK-LABEL: act_hf:
; CHECK: activation.hf = mxmem(r0,r1):above
; CHECK-NEXT: weight.hf = mxmem(r2,r3)
; CHECK: activation.hf = mxmem(r0,r1):dilate
; CHECK-NEXT: weight.hf = mxmem(r2,r3)
define void @act_hf(i32 %a, i32 %b, i32 %c, i32 %d) #0 {
entry:
  call void @llvm.hexagon.M8.mxmemu.blk.sm.act.hf(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.hf(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmemd.blk.sm.act.hf(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.hf(i32 %c, i32 %d)
  ret void
}

; Weight loads of type b.
; CHECK-LABEL: wei_b:
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.b = mxmem(r2,r3)
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.b = mxmem(r2,r3):after
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.b = mxmem(r2,r3):dilate
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.b = mxmem(r2,r3):deep
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.b = mxmem(r2,r3):drop
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.b = mxmem(r2,r3):single
define void @wei_b(i32 %a, i32 %b, i32 %c, i32 %d) #0 {
entry:
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.b(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmema.wei.b(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdi.wei.b(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdp.wei.b(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdr.wei.b(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmems.wei.b(i32 %c, i32 %d)
  ret void
}

; Weight loads of type b1.
; CHECK-LABEL: wei_b1:
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.ubit = mxmem(r2,r3)
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.ubit = mxmem(r2,r3):after
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.ubit = mxmem(r2,r3):dilate
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.ubit = mxmem(r2,r3):deep
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.ubit = mxmem(r2,r3):drop
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.ubit = mxmem(r2,r3):single
define void @wei_b1(i32 %a, i32 %b, i32 %c, i32 %d) #0 {
entry:
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.b1(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmema.wei.b1(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdi.wei.b1(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdp.wei.b1(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdr.wei.b1(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmems.wei.b1(i32 %c, i32 %d)
  ret void
}

; Weight loads of type c.
; CHECK-LABEL: wei_c:
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.c = mxmem(r2,r3)
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.c = mxmem(r2,r3):after
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.c = mxmem(r2,r3):dilate
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.c = mxmem(r2,r3):deep
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.c = mxmem(r2,r3):drop
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.c = mxmem(r2,r3):single
define void @wei_c(i32 %a, i32 %b, i32 %c, i32 %d) #0 {
entry:
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.c(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmema.wei.c(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdi.wei.c(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdp.wei.c(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdr.wei.c(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmems.wei.c(i32 %c, i32 %d)
  ret void
}

; Weight loads of type n.
; CHECK-LABEL: wei_n:
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.n = mxmem(r2,r3)
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.n = mxmem(r2,r3):after
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.n = mxmem(r2,r3):dilate
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.n = mxmem(r2,r3):deep
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.n = mxmem(r2,r3):drop
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.n = mxmem(r2,r3):single
define void @wei_n(i32 %a, i32 %b, i32 %c, i32 %d) #0 {
entry:
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.n(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmema.wei.n(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdi.wei.n(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdp.wei.n(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdr.wei.n(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmems.wei.n(i32 %c, i32 %d)
  ret void
}

; Weight loads of type sb1.
; CHECK-LABEL: wei_sb1:
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.sbit = mxmem(r2,r3)
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.sbit = mxmem(r2,r3):after
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.sbit = mxmem(r2,r3):dilate
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.sbit = mxmem(r2,r3):deep
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.sbit = mxmem(r2,r3):drop
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.sbit = mxmem(r2,r3):single
define void @wei_sb1(i32 %a, i32 %b, i32 %c, i32 %d) #0 {
entry:
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.sb1(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmema.wei.sb1(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdi.wei.sb1(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdp.wei.sb1(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdr.wei.sb1(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmems.wei.sb1(i32 %c, i32 %d)
  ret void
}

; Weight loads of type sc.
; CHECK-LABEL: wei_sc:
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.sc = mxmem(r2,r3)
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.sc = mxmem(r2,r3):after
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.sc = mxmem(r2,r3):dilate
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.sc = mxmem(r2,r3):deep
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.sc = mxmem(r2,r3):drop
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.sc = mxmem(r2,r3):single
define void @wei_sc(i32 %a, i32 %b, i32 %c, i32 %d) #0 {
entry:
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.sc(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmema.wei.sc(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdi.wei.sc(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdp.wei.sc(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdr.wei.sc(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmems.wei.sc(i32 %c, i32 %d)
  ret void
}

; Weight loads of type sm.
; CHECK-LABEL: wei_sm:
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.sm = mxmem(r2,r3)
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.sm = mxmem(r2,r3):after
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.sm = mxmem(r2,r3):dilate
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.sm = mxmem(r2,r3):deep
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.sm = mxmem(r2,r3):drop
; CHECK: activation.ub = mxmem(r0,r1)
; CHECK-NEXT: weight.sm = mxmem(r2,r3):single
define void @wei_sm(i32 %a, i32 %b, i32 %c, i32 %d) #0 {
entry:
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmem.wei.sm(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmema.wei.sm(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdi.wei.sm(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdp.wei.sm(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdr.wei.sm(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmems.wei.sm(i32 %c, i32 %d)
  ret void
}

; Weight loads of half floats.
; CHECK-LABEL: wei_hf:
; CHECK: activation.hf = mxmem(r0,r1)
; CHECK-NEXT: weight.hf = mxmem(r2,r3):after
; CHECK: activation.hf = mxmem(r0,r1)
; CHECK-NEXT: weight.hf = mxmem(r2,r3):dilate
; CHECK: activation.hf = mxmem(r0,r1)
; CHECK-NEXT: weight.hf = mxmem(r2,r3):drop
; CHECK: activation.hf = mxmem(r0,r1)
; CHECK-NEXT: weight.hf = mxmem(r2,r3):single
define void @wei_hf(i32 %a, i32 %b, i32 %c, i32 %d) #0 {
entry:
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.hf(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmema.wei.hf(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.hf(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdi.wei.hf(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.hf(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmemdr.wei.hf(i32 %c, i32 %d)
  call void @llvm.hexagon.M8.mxmem.blk.sm.act.hf(i32 %a, i32 %b)
  call void @llvm.hexagon.M8.mxmems.wei.hf(i32 %c, i32 %d)
  ret void
}

declare void @llvm.hexagon.M8.mxclracc()
declare void @llvm.hexagon.M8.mxcvta.sat.uh(ptr, i32)
declare void @llvm.hexagon.M8.mxcvta.sat.uh.r(ptr, i32)
declare void @llvm.hexagon.M8.mxcvta.uh(ptr, i32)
declare void @llvm.hexagon.M8.mxcvta.uh.r(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtb.sat.uh(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtb.sat.uh.r(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtb.uh(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtb.uh.r(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtl.dm.sat.ub(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtl.dm.sat.ub.r(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtl.dm.ub(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtl.dm.ub.r(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtl.sat.hf(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtl.sat.hf.r(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtl.sat.pos.hf(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtl.sat.pos.hf.r(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtl.sat.ub(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtl.sat.ub.r(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtl.ub(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtl.ub.r(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtr.dm.sat.ub(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtr.dm.sat.ub.r(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtr.dm.ub(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtr.dm.ub.r(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtr.sat.hf(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtr.sat.hf.r(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtr.sat.pos.hf(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtr.sat.pos.hf.r(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtr.sat.ub(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtr.sat.ub.r(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtr.ub(ptr, i32)
declare void @llvm.hexagon.M8.mxcvtr.ub.r(ptr, i32)
declare void @llvm.hexagon.M8.mxmem.bias(ptr)
declare void @llvm.hexagon.M8.mxmem.blk.dm.act.ub(i32, i32)
declare void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32, i32)
declare void @llvm.hexagon.M8.mxmem.dm.act.ub(i32, i32)
declare void @llvm.hexagon.M8.mxmem.sm.act.ub(i32, i32)
declare void @llvm.hexagon.M8.mxmem.st.bias(ptr)
declare void @llvm.hexagon.M8.mxmem.wei.b(i32, i32)
declare void @llvm.hexagon.M8.mxmem.wei.b1(i32, i32)
declare void @llvm.hexagon.M8.mxmem.wei.c(i32, i32)
declare void @llvm.hexagon.M8.mxmem.wei.n(i32, i32)
declare void @llvm.hexagon.M8.mxmem.wei.sb1(i32, i32)
declare void @llvm.hexagon.M8.mxmem.wei.sc(i32, i32)
declare void @llvm.hexagon.M8.mxmem.wei.sm(i32, i32)
declare void @llvm.hexagon.M8.mxmema.wei.b(i32, i32)
declare void @llvm.hexagon.M8.mxmema.wei.b1(i32, i32)
declare void @llvm.hexagon.M8.mxmema.wei.c(i32, i32)
declare void @llvm.hexagon.M8.mxmema.wei.hf(i32, i32)
declare void @llvm.hexagon.M8.mxmema.wei.n(i32, i32)
declare void @llvm.hexagon.M8.mxmema.wei.sb1(i32, i32)
declare void @llvm.hexagon.M8.mxmema.wei.sc(i32, i32)
declare void @llvm.hexagon.M8.mxmema.wei.sm(i32, i32)
declare void @llvm.hexagon.M8.mxmemd.blk.dm.act.ub(i32, i32)
declare void @llvm.hexagon.M8.mxmemd.blk.sm.act.hf(i32, i32)
declare void @llvm.hexagon.M8.mxmemd.blk.sm.act.ub(i32, i32)
declare void @llvm.hexagon.M8.mxmemdi.wei.b(i32, i32)
declare void @llvm.hexagon.M8.mxmemdi.wei.b1(i32, i32)
declare void @llvm.hexagon.M8.mxmemdi.wei.c(i32, i32)
declare void @llvm.hexagon.M8.mxmemdi.wei.hf(i32, i32)
declare void @llvm.hexagon.M8.mxmemdi.wei.n(i32, i32)
declare void @llvm.hexagon.M8.mxmemdi.wei.sb1(i32, i32)
declare void @llvm.hexagon.M8.mxmemdi.wei.sc(i32, i32)
declare void @llvm.hexagon.M8.mxmemdi.wei.sm(i32, i32)
declare void @llvm.hexagon.M8.mxmemdp.wei.b(i32, i32)
declare void @llvm.hexagon.M8.mxmemdp.wei.b1(i32, i32)
declare void @llvm.hexagon.M8.mxmemdp.wei.c(i32, i32)
declare void @llvm.hexagon.M8.mxmemdp.wei.n(i32, i32)
declare void @llvm.hexagon.M8.mxmemdp.wei.sb1(i32, i32)
declare void @llvm.hexagon.M8.mxmemdp.wei.sc(i32, i32)
declare void @llvm.hexagon.M8.mxmemdp.wei.sm(i32, i32)
declare void @llvm.hexagon.M8.mxmemdr.wei.b(i32, i32)
declare void @llvm.hexagon.M8.mxmemdr.wei.b1(i32, i32)
declare void @llvm.hexagon.M8.mxmemdr.wei.c(i32, i32)
declare void @llvm.hexagon.M8.mxmemdr.wei.hf(i32, i32)
declare void @llvm.hexagon.M8.mxmemdr.wei.n(i32, i32)
declare void @llvm.hexagon.M8.mxmemdr.wei.sb1(i32, i32)
declare void @llvm.hexagon.M8.mxmemdr.wei.sc(i32, i32)
declare void @llvm.hexagon.M8.mxmemdr.wei.sm(i32, i32)
declare void @llvm.hexagon.M8.mxmems.blk.dm.act.ub(i32, i32)
declare void @llvm.hexagon.M8.mxmems.blk.sm.act.ub(i32, i32)
declare void @llvm.hexagon.M8.mxmems.wei.b(i32, i32)
declare void @llvm.hexagon.M8.mxmems.wei.b1(i32, i32)
declare void @llvm.hexagon.M8.mxmems.wei.c(i32, i32)
declare void @llvm.hexagon.M8.mxmems.wei.hf(i32, i32)
declare void @llvm.hexagon.M8.mxmems.wei.n(i32, i32)
declare void @llvm.hexagon.M8.mxmems.wei.sb1(i32, i32)
declare void @llvm.hexagon.M8.mxmems.wei.sc(i32, i32)
declare void @llvm.hexagon.M8.mxmems.wei.sm(i32, i32)
declare void @llvm.hexagon.M8.mxmemu.blk.dm.act.ub(i32, i32)
declare void @llvm.hexagon.M8.mxmemu.blk.sm.act.hf(i32, i32)
declare void @llvm.hexagon.M8.mxmemu.blk.sm.act.ub(i32, i32)
declare void @llvm.hexagon.M8.mxswap()
declare void @llvm.hexagon.M8.mxswap.hf()

attributes #0 = { nounwind }
