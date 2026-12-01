; RUN: opt -S -mtriple=amdgcn -mcpu=gfx1250 -passes=amdgpu-annotate-uniform < %s | FileCheck %s

; A tensor load writes only LDS, so it does not clobber a global load. A tensor
; store writes global memory and still clobbers.

declare void @llvm.amdgcn.tensor.load.to.lds(<4 x i32>, <8 x i32>, <4 x i32>, <4 x i32>, <8 x i32>, i32)
declare void @llvm.amdgcn.tensor.store.from.lds(<4 x i32>, <8 x i32>, <4 x i32>, <4 x i32>, <8 x i32>, i32)

; CHECK-LABEL: @global_load_after_tensor_load(
; CHECK: call void @llvm.amdgcn.tensor.load.to.lds(
; CHECK-NEXT: %load = load i32, ptr addrspace(1) %in, align 4, !amdgpu.noclobber !0
define amdgpu_kernel void @global_load_after_tensor_load(ptr addrspace(1) %in, ptr addrspace(1) %out, <4 x i32> inreg %d0, <8 x i32> inreg %d1) {
  call void @llvm.amdgcn.tensor.load.to.lds(<4 x i32> %d0, <8 x i32> %d1, <4 x i32> zeroinitializer, <4 x i32> zeroinitializer, <8 x i32> zeroinitializer, i32 0)
  %load = load i32, ptr addrspace(1) %in, align 4
  store i32 %load, ptr addrspace(1) %out, align 4
  ret void
}

; CHECK-LABEL: @global_load_after_tensor_store(
; CHECK: call void @llvm.amdgcn.tensor.store.from.lds(
; CHECK-NEXT: %load = load i32, ptr addrspace(1) %in, align 4{{$}}
define amdgpu_kernel void @global_load_after_tensor_store(ptr addrspace(1) %in, ptr addrspace(1) %out, <4 x i32> inreg %d0, <8 x i32> inreg %d1) {
  call void @llvm.amdgcn.tensor.store.from.lds(<4 x i32> %d0, <8 x i32> %d1, <4 x i32> zeroinitializer, <4 x i32> zeroinitializer, <8 x i32> zeroinitializer, i32 0)
  %load = load i32, ptr addrspace(1) %in, align 4
  store i32 %load, ptr addrspace(1) %out, align 4
  ret void
}
