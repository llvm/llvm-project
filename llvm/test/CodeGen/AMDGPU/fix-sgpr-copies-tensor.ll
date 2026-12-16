; RUN: llc -mtriple=amdgpu12.50-amd-amdhsa -global-isel=0 -verify-machineinstrs < %s | FileCheck %s

; A potentially aliasing store forces the uniform load through VMEM.
; Reading one word into an SGPR before the add avoids reading back all
; eight words of the load descriptor or all four of the store descriptor.

define amdgpu_kernel void @load_d4(ptr addrspace(1) %p, ptr addrspace(1) %out, i32 %inc, <4 x i32> %d0, <8 x i32> %d1, <4 x i32> %d2, <4 x i32> %d3) {
; CHECK-LABEL: load_d4:
; CHECK: global_load_b32 [[VAL:v[0-9]+]],
; CHECK: v_readfirstlane_b32 [[LANE:s[0-9]+]], [[VAL]]
; CHECK-NOT: v_readfirstlane_b32
; CHECK: s_add_co_i32 {{s[0-9]+}}, [[LANE]],
; CHECK-NOT: v_readfirstlane_b32
; CHECK: tensor_load_to_lds
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %dst = getelementptr i32, ptr addrspace(1) %out, i32 %tid
  store i32 %tid, ptr addrspace(1) %dst
  %v = load i32, ptr addrspace(1) %p
  %sum = add i32 %v, %inc
  %desc = insertelement <8 x i32> %d1, i32 %sum, i32 2
  call void @llvm.amdgcn.tensor.load.to.lds(<4 x i32> %d0, <8 x i32> %desc, <4 x i32> %d2, <4 x i32> %d3, <8 x i32> zeroinitializer, i32 0)
  ret void
}

define amdgpu_kernel void @store_d2(ptr addrspace(1) %p, ptr addrspace(1) %out, i32 %inc, <4 x i32> %d0, <8 x i32> %d1) {
; CHECK-LABEL: store_d2:
; CHECK: global_load_b32 [[VAL:v[0-9]+]],
; CHECK: v_readfirstlane_b32 [[LANE:s[0-9]+]], [[VAL]]
; CHECK-NOT: v_readfirstlane_b32
; CHECK: s_add_co_i32 {{s[0-9]+}}, [[LANE]],
; CHECK-NOT: v_readfirstlane_b32
; CHECK: tensor_store_from_lds
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %dst = getelementptr i32, ptr addrspace(1) %out, i32 %tid
  store i32 %tid, ptr addrspace(1) %dst
  %v = load i32, ptr addrspace(1) %p
  %sum = add i32 %v, %inc
  %desc = insertelement <4 x i32> %d0, i32 %sum, i32 2
  call void @llvm.amdgcn.tensor.store.from.lds(<4 x i32> %desc, <8 x i32> %d1, <4 x i32> zeroinitializer, <4 x i32> zeroinitializer, <8 x i32> zeroinitializer, i32 0)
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
