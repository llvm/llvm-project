; RUN: llc -mtriple=amdgpu12.50-amd-amdhsa -amdgpu-expert-scheduling-mode -verify-machineinstrs %s -o - | FileCheck %s
; RUN: llc -mtriple=amdgpu12.51-amd-amdhsa -amdgpu-expert-scheduling-mode -verify-machineinstrs %s -o - | FileCheck %s

; LD_SCALE and WMMA produce two credits, but the independent wide
; result supplies only one ordering guarantee for the earlier write.
; CHECK: v_wmma_bf16_16x16x32_bf16
; CHECK: v_wmma_scale_f32_16x16x128_f8f6f4
; CHECK: s_wait_alu depctr_va_vdst(1)
; CHECK-NEXT: global_store_b128
define amdgpu_kernel void @k(ptr addrspace(1) %out, ptr addrspace(1) %in) {
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %ap = getelementptr <8 x i32>, ptr addrspace(1) %in, i32 %id
  %a = load <8 x i32>, ptr addrspace(1) %ap
  %b = bitcast <8 x i32> %a to <16 x bfloat>
  %addr = getelementptr <8 x i32>, ptr addrspace(1) %out, i32 %id
  %addr2 = getelementptr i8, ptr addrspace(1) %addr, i32 16
  %d = call <8 x bfloat> @llvm.amdgcn.wmma.bf16.16x16x32.bf16.v8bf16.v16bf16(<16 x bfloat> %b, <16 x bfloat> %b, i16 0, <8 x bfloat> zeroinitializer, i1 false, i1 false)
  %e = call <8 x float> @llvm.amdgcn.wmma.scale.f32.16x16x128.f8f6f4.v8f32.v8i32.v8i32(i32 4, <8 x i32> %a, i32 4, <8 x i32> %a, i16 0, <8 x float> zeroinitializer, i32 1, i32 0, i32 %id, i32 1, i32 0, i32 %id, i1 false, i1 false)
  %e0 = extractelement <8 x float> %e, i32 0
  store <8 x bfloat> %d, ptr addrspace(1) %addr
  store float %e0, ptr addrspace(1) %addr2
  ret void
}
