; RUN: llc -mtriple=amdgpu12.50-amd-amdhsa -global-isel=0 -verify-machineinstrs < %s | FileCheck %s

; The store may alias both inputs. Each VMEM load should need one lane
; read, even though the two descriptors have eight and four words.
; CHECK-LABEL: copy_tile:
; CHECK-COUNT-2: v_readfirstlane_b32
; CHECK-NOT: v_readfirstlane_b32
; CHECK: s_endpgm
define amdgpu_kernel void @copy_tile(ptr addrspace(1) %p, ptr addrspace(1) %q, ptr addrspace(1) %out, i32 %inc, <4 x i32> %d0, <8 x i32> %d1, <4 x i32> %d2, <4 x i32> %d3) {
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %dst = getelementptr i32, ptr addrspace(1) %out, i32 %tid
  store i32 %tid, ptr addrspace(1) %dst
  %src_val = load i32, ptr addrspace(1) %p
  %src_sum = add i32 %src_val, %inc
  %src_desc = insertelement <8 x i32> %d1, i32 %src_sum, i32 2
  call void @llvm.amdgcn.tensor.load.to.lds(<4 x i32> %d0, <8 x i32> %src_desc, <4 x i32> %d2, <4 x i32> %d3, <8 x i32> zeroinitializer, i32 0)
  %dst_val = load i32, ptr addrspace(1) %q
  %dst_sum = add i32 %dst_val, %inc
  %dst_desc = insertelement <4 x i32> %d0, i32 %dst_sum, i32 2
  call void @llvm.amdgcn.tensor.store.from.lds(<4 x i32> %dst_desc, <8 x i32> %d1, <4 x i32> zeroinitializer, <4 x i32> zeroinitializer, <8 x i32> zeroinitializer, i32 0)
  ret void
}

; Do not extend the scalar live range for a result also used by a vector XOR.
; CHECK-LABEL: mixed_use:
; CHECK: v_add_nc_u32
; CHECK: tensor_store_from_lds
define amdgpu_kernel void @mixed_use(ptr addrspace(1) %p, ptr addrspace(1) %out, i32 %inc, <4 x i32> %d0, <8 x i32> %d1) {
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %dst = getelementptr i32, ptr addrspace(1) %out, i32 %tid
  store i32 %tid, ptr addrspace(1) %dst
  %v = load i32, ptr addrspace(1) %p
  %sum = add i32 %v, %inc
  %desc = insertelement <4 x i32> %d0, i32 %sum, i32 2
  call void @llvm.amdgcn.tensor.store.from.lds(<4 x i32> %desc, <8 x i32> %d1, <4 x i32> zeroinitializer, <4 x i32> zeroinitializer, <8 x i32> zeroinitializer, i32 0)
  %x = xor i32 %sum, %tid
  store i32 %x, ptr addrspace(1) %dst
  ret void
}

declare i32 @llvm.amdgcn.workitem.id.x()
declare void @llvm.amdgcn.tensor.load.to.lds(<4 x i32>, <8 x i32>, <4 x i32>, <4 x i32>, <8 x i32>, i32)
declare void @llvm.amdgcn.tensor.store.from.lds(<4 x i32>, <8 x i32>, <4 x i32>, <4 x i32>, <8 x i32>, i32)
