; RUN: opt -S -passes=vector-combine -mtriple=spirv1.6-unknown-vulkan1.3-compute %s | FileCheck %s --check-prefix=SHADER
; RUN: opt -S -passes=vector-combine -mtriple=spirv64-unknown-opencl %s | FileCheck %s --check-prefix=KERNEL

; A shader should keep the scalar load of a splatted constant buffer member. An
; OpenCL kernel should widen it to a vector load at the member's address.

define <4 x float> @splat_member(ptr addrspace(12) align 4 dereferenceable(16) %p, <4 x float> %v) {
; SHADER-LABEL: define <4 x float> @splat_member(
; SHADER:         %s = load float, ptr addrspace(12) %p, align 4
; SHADER-NEXT:    %ins = insertelement <4 x float> poison, float %s, i64 0
; SHADER-NOT:     load <{{[0-9]+}} x float>
;
; KERNEL-LABEL: define <4 x float> @splat_member(
; KERNEL:         load <{{[0-9]+}} x float>, ptr addrspace(12) %p, align 4
; KERNEL-NOT:     load float
;
  %s = load float, ptr addrspace(12) %p, align 4
  %ins = insertelement <4 x float> poison, float %s, i64 0
  %splat = shufflevector <4 x float> %ins, <4 x float> poison, <4 x i32> zeroinitializer
  %mul = fmul <4 x float> %splat, %v
  ret <4 x float> %mul
}
