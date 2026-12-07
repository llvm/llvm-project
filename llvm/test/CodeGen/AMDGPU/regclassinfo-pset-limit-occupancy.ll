; REQUIRES: asserts
; RUN: llc -mtriple=amdgpu9.0a-amd-amdhsa -enable-new-pm=0 \
; RUN:   -debug-only=machine-scheduler -filetype=null %s 2>&1 | FileCheck %s
; RUN: llc -mtriple=amdgpu9.0a-amd-amdhsa -enable-new-pm=1 \
; RUN:   -debug-only=machine-scheduler -filetype=null %s 2>&1 | FileCheck %s
;
; Both kernels reach the same VGPR pressure, but kernel_large uses more LDS
; and has a higher pressure limit. When the legacy PM reuses RegisterClassInfo,
; kernel_large must not inherit kernel_small's limit.
;
; CHECK: # Machine code for function kernel_small:
; CHECK: Starting occupancy is 8.
; CHECK: VGPR_32 Limit 64 Actual [[#VGPR_PRESSURE:]]
; CHECK: # Machine code for function kernel_large:
; CHECK: Starting occupancy is 1.
; CHECK-NOT: VGPR_32 Limit
; CHECK: Max Pressure: {{.*}}VGPR_32=[[#VGPR_PRESSURE]]{{( |$)}}
; CHECK-NOT: VGPR_32 Limit
; CHECK: VGPRCriticalLimit =

@lds.small = internal addrspace(3) global [16 x i32] poison, align 16
@lds.large = internal addrspace(3) global [16384 x i32] poison, align 16

define internal void @create_pressure(ptr addrspace(1) %in,
                                      ptr addrspace(1) %out) alwaysinline {
entry:
  %p0 = getelementptr inbounds float, ptr addrspace(1) %in, i64 0
  %v0 = load volatile <32 x float>, ptr addrspace(1) %p0, align 4
  %p1 = getelementptr inbounds float, ptr addrspace(1) %in, i64 32
  %v1 = load volatile <32 x float>, ptr addrspace(1) %p1, align 4
  %p2 = getelementptr inbounds float, ptr addrspace(1) %in, i64 64
  %v2 = load volatile <8 x float>, ptr addrspace(1) %p2, align 4
  call void asm sideeffect "", "v,v,v"(<32 x float> %v0, <32 x float> %v1, <8 x float> %v2)
  %first = extractelement <32 x float> %v0, i64 0
  store float %first, ptr addrspace(1) %out, align 4
  ret void
}

define amdgpu_kernel void @kernel_small(ptr addrspace(1) %in,
                                  ptr addrspace(1) %out) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %slot = and i32 %tid, 15
  %lp = getelementptr inbounds [16 x i32], ptr addrspace(3) @lds.small, i32 0, i32 %slot
  store volatile i32 %tid, ptr addrspace(3) %lp, align 4
  %unused = load volatile i32, ptr addrspace(3) %lp, align 4
  call void @create_pressure(ptr addrspace(1) %in, ptr addrspace(1) %out)
  ret void
}

define amdgpu_kernel void @kernel_large(ptr addrspace(1) %in,
                                  ptr addrspace(1) %out) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %slot = and i32 %tid, 15
  %lp = getelementptr inbounds [16384 x i32], ptr addrspace(3) @lds.large, i32 0, i32 %slot
  store volatile i32 %tid, ptr addrspace(3) %lp, align 4
  %unused = load volatile i32, ptr addrspace(3) %lp, align 4
  call void @create_pressure(ptr addrspace(1) %in, ptr addrspace(1) %out)
  ret void
}

attributes #0 = { noinline nounwind "amdgpu-flat-work-group-size"="64,64" }
