; RUN: opt -S -O3 -mtriple=spirv1.6-unknown-vulkan1.3-compute %s | FileCheck %s --check-prefix=SHADER --implicit-check-not='load <{{.*}}>, ptr addrspace(12)'
; RUN: opt -S -O3 -mtriple=spirv64-unknown-opencl %s | FileCheck %s --check-prefix=KERNEL

; In a shader, the float member at byte 52 and the int member at byte 60 should
; keep their own scalar loads. In an OpenCL kernel, the float load should be
; widened to <4 x float> and the int member read from that wider load.

define void @int_neighbour(ptr addrspace(12) align 4 dereferenceable(68) %cb, ptr addrspace(11) %in, ptr addrspace(11) %out) {
; SHADER-LABEL: define void @int_neighbour(
; SHADER-DAG:     load float, ptr addrspace(12)
; SHADER-DAG:     load i32, ptr addrspace(12)
;
; KERNEL-LABEL: define void @int_neighbour(
; KERNEL:         load <4 x float>, ptr addrspace(12)
; KERNEL-NOT:     load i32, ptr addrspace(12)
;
  %v = load <4 x float>, ptr addrspace(11) %in, align 4
  %lo.p = getelementptr inbounds nuw i8, ptr addrspace(12) %cb, i32 52
  %lo = load float, ptr addrspace(12) %lo.p, align 4
  %lo.ins = insertelement <4 x float> poison, float %lo, i64 0
  %lo.splat = shufflevector <4 x float> %lo.ins, <4 x float> poison, <4 x i32> zeroinitializer
  %mul = fmul <4 x float> %lo.splat, %v
  %i.p = getelementptr inbounds nuw i8, ptr addrspace(12) %cb, i32 60
  %i = load i32, ptr addrspace(12) %i.p, align 4
  %i.f = sitofp i32 %i to float
  %i.ins = insertelement <4 x float> poison, float %i.f, i64 0
  %i.splat = shufflevector <4 x float> %i.ins, <4 x float> poison, <4 x i32> zeroinitializer
  %add = fadd <4 x float> %i.splat, %mul
  store <4 x float> %add, ptr addrspace(11) %out, align 4
  ret void
}
