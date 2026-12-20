; RUN: opt -S -passes=slp-vectorizer -mtriple=spirv1.6-unknown-vulkan1.3-compute %s | FileCheck %s --check-prefix=SHADER
; RUN: opt -S -passes=slp-vectorizer -mtriple=spirv64-unknown-opencl %s | FileCheck %s --check-prefix=KERNEL

; A float4 built from four consecutive constant buffer members should keep four
; scalar loads in a shader. An OpenCL kernel should load them as one vector.

define void @build_from_members(ptr addrspace(12) align 4 dereferenceable(16) %p, ptr addrspace(11) %out) {
; SHADER-LABEL: define void @build_from_members(
; SHADER-COUNT-4: load float, ptr addrspace(12)
; SHADER-NOT:     load <4 x float>
;
; KERNEL-LABEL: define void @build_from_members(
; KERNEL:         load <4 x float>, ptr addrspace(12) %p, align 4
; KERNEL-NOT:     load float
;
  %a = load float, ptr addrspace(12) %p, align 4
  %pb = getelementptr inbounds i8, ptr addrspace(12) %p, i32 4
  %b = load float, ptr addrspace(12) %pb, align 4
  %pc = getelementptr inbounds i8, ptr addrspace(12) %p, i32 8
  %c = load float, ptr addrspace(12) %pc, align 4
  %pd = getelementptr inbounds i8, ptr addrspace(12) %p, i32 12
  %d = load float, ptr addrspace(12) %pd, align 4
  %v0 = insertelement <4 x float> poison, float %a, i64 0
  %v1 = insertelement <4 x float> %v0, float %b, i64 1
  %v2 = insertelement <4 x float> %v1, float %c, i64 2
  %v3 = insertelement <4 x float> %v2, float %d, i64 3
  store <4 x float> %v3, ptr addrspace(11) %out, align 4
  ret void
}
