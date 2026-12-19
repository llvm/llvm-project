; RUN: opt %s -passes='print<uniformity>' -disable-output 2>&1 | FileCheck %s

target datalayout = "e-i64:64-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

; CHECK-LABEL: for function 'uniform_sregs'
; CHECK-NOT: DIVERGENT
define ptx_kernel void @uniform_sregs() {
  %ctaid.x = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %ntid.x = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %nctaid.x = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %tid.w = call i32 @llvm.nvvm.read.ptx.sreg.tid.w()
  %warpsize = call i32 @llvm.nvvm.read.ptx.sreg.warpsize()
  %nwarpid = call i32 @llvm.nvvm.read.ptx.sreg.nwarpid()
  %nsmid = call i32 @llvm.nvvm.read.ptx.sreg.nsmid()
  %gridid = call i32 @llvm.nvvm.read.ptx.sreg.gridid()
  %envreg0 = call i32 @llvm.nvvm.read.ptx.sreg.envreg0()
  %clusterid.x = call i32 @llvm.nvvm.read.ptx.sreg.clusterid.x()
  %cluster_ctarank = call i32 @llvm.nvvm.read.ptx.sreg.cluster.ctarank()
  %dynamic_smem_size = call i32 @llvm.nvvm.read.ptx.sreg.dynamic_smem_size()
  ret void
}

; CHECK-LABEL: for function 'uniform_pure_intrinsics'
; CHECK-NOT: DIVERGENT
define ptx_kernel void @uniform_pure_intrinsics(ptr addrspace(1) %out, i32 %n, float %x) {
  %ctaid = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %smax = call i32 @llvm.smax.i32(i32 %n, i32 %ctaid)
  %ctpop = call i32 @llvm.ctpop.i32(i32 %smax)
  %mul24 = call i32 @llvm.nvvm.mul24.i(i32 %ctpop, i32 %n)
  %fma = call float @llvm.fma.f32(float %x, float %x, float %x)
  %cond = icmp slt i32 %mul24, 0
  br i1 %cond, label %then, label %exit
then:
  store float %fma, ptr addrspace(1) %out
  br label %exit
exit:
  ret void
}

; Lanes may read %warpid and %smid at different times across a reschedule.
; CHECK-LABEL: for function 'divergent_sregs'
; CHECK: DIVERGENT: %tid.x =
; CHECK: DIVERGENT: %tid.y =
; CHECK: DIVERGENT: %tid.z =
; CHECK: DIVERGENT: %laneid =
; CHECK: DIVERGENT: %lanemask_eq =
; CHECK: DIVERGENT: %lanemask_le =
; CHECK: DIVERGENT: %lanemask_lt =
; CHECK: DIVERGENT: %lanemask_ge =
; CHECK: DIVERGENT: %lanemask_gt =
; CHECK: DIVERGENT: %warpid =
; CHECK: DIVERGENT: %smid =
; CHECK: DIVERGENT: %clock =
; CHECK: DIVERGENT: %clock64 =
; CHECK: DIVERGENT: %globaltimer =
define ptx_kernel void @divergent_sregs() {
  %tid.x = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %tid.y = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %tid.z = call i32 @llvm.nvvm.read.ptx.sreg.tid.z()
  %laneid = call i32 @llvm.nvvm.read.ptx.sreg.laneid()
  %lanemask_eq = call i32 @llvm.nvvm.read.ptx.sreg.lanemask.eq()
  %lanemask_le = call i32 @llvm.nvvm.read.ptx.sreg.lanemask.le()
  %lanemask_lt = call i32 @llvm.nvvm.read.ptx.sreg.lanemask.lt()
  %lanemask_ge = call i32 @llvm.nvvm.read.ptx.sreg.lanemask.ge()
  %lanemask_gt = call i32 @llvm.nvvm.read.ptx.sreg.lanemask.gt()
  %warpid = call i32 @llvm.nvvm.read.ptx.sreg.warpid()
  %smid = call i32 @llvm.nvvm.read.ptx.sreg.smid()
  %clock = call i32 @llvm.nvvm.read.ptx.sreg.clock()
  %clock64 = call i64 @llvm.nvvm.read.ptx.sreg.clock64()
  %globaltimer = call i64 @llvm.nvvm.read.ptx.sreg.globaltimer()
  ret void
}

; %smax.tid inherits divergence from %tid. The other calls are divergence
; sources even with uniform operands.
; CHECK-LABEL: for function 'divergent_calls'
; CHECK: DIVERGENT: %smax.tid =
; CHECK: DIVERGENT: %shfl =
; CHECK: DIVERGENT: %mma =
; CHECK: DIVERGENT: %masked.load =
; CHECK: DIVERGENT: %func =
define ptx_kernel void @divergent_calls(ptr addrspace(1) %p, i32 %n) {
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %smax.tid = call i32 @llvm.smax.i32(i32 %n, i32 %tid)
  %shfl = call i32 @llvm.nvvm.shfl.sync.idx.i32(i32 -1, i32 %n, i32 0, i32 31)
  %mma = call { float, float, float, float } @llvm.nvvm.mma.m16n8k4.row.col.tf32(i32 %n, i32 %n, i32 %n, float 0.0, float 0.0, float 0.0, float 0.0)
  %masked.load = call <2 x i32> @llvm.masked.load.v2i32.p1(ptr addrspace(1) align 8 %p, <2 x i1> splat (i1 true), <2 x i32> poison)
  %func = call i32 @func(i32 %n)
  ret void
}

declare i32 @func(i32) memory(none)
