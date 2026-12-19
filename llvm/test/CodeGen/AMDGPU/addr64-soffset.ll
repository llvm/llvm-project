; RUN: llc -mtriple=amdgpu6.00-amd-amdhsa -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu7.00-amd-amdhsa -verify-machineinstrs < %s | FileCheck %s

; Both the descriptor base and the scalar offset vary by lane. Legalize the
; offset on the new ADDR64 instruction after folding the descriptor base.
define amdgpu_kernel void @divergent_rsrc_soffset(ptr addrspace(1) %in, ptr addrspace(1) %out) {
; CHECK-LABEL: divergent_rsrc_soffset:
; CHECK: v_readfirstlane_b32 [[SOFFSET:s[0-9]+]],
; CHECK: buffer_load_dword {{.*}}, [[SOFFSET]] addr64
; CHECK: s_cbranch_execnz
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %addr = getelementptr i32, ptr addrspace(1) %in, i32 %tid
  %rsrc = call ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p1.i32(ptr addrspace(1) %addr, i16 0, i32 -1, i32 822099968)
  %value = call i32 @llvm.amdgcn.raw.ptr.buffer.load.i32(ptr addrspace(8) %rsrc, i32 0, i32 %tid, i32 0)
  %dst = getelementptr i32, ptr addrspace(1) %out, i32 %tid
  store i32 %value, ptr addrspace(1) %dst
  ret void
}

; The exact store has no ADDR64 mapping. Waterfall the descriptor and
; scalar offset together.
define amdgpu_kernel void @divergent_store(ptr addrspace(1) %base) {
; CHECK-LABEL: divergent_store:
; CHECK-DAG: v_cmp_eq_u64
; CHECK-DAG: v_cmp_eq_u32
; CHECK: buffer_store_dword {{.*}}, off,
; CHECK: s_cbranch_execnz
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = shl i32 %tid, 2
  %addr = getelementptr i32, ptr addrspace(1) %base, i32 %tid
  %rsrc = call ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p1.i32(ptr addrspace(1) %addr, i16 0, i32 -1, i32 822099968)
  call void @llvm.amdgcn.raw.ptr.buffer.store.i32(i32 %tid, ptr addrspace(8) %rsrc, i32 0, i32 %offset, i32 0)
  ret void
}

; The no-return atomic has an ADDR64 form but no swz operand.
define amdgpu_kernel void @divergent_atomic_noret(ptr addrspace(1) %base) {
; CHECK-LABEL: divergent_atomic_noret:
; CHECK: v_readfirstlane_b32 [[ATOMIC_OFFSET:s[0-9]+]],
; CHECK: buffer_atomic_add {{.*}}, [[ATOMIC_OFFSET]] addr64{{$}}
; CHECK: s_cbranch_execnz
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = shl i32 %tid, 2
  %addr = getelementptr i32, ptr addrspace(1) %base, i32 %tid
  %rsrc = call ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p1.i32(ptr addrspace(1) %addr, i16 0, i32 -1, i32 822099968)
  %unused = call i32 @llvm.amdgcn.raw.ptr.buffer.atomic.add.i32(i32 1, ptr addrspace(8) %rsrc, i32 0, i32 %offset, i32 0)
  ret void
}

declare i32 @llvm.amdgcn.workitem.id.x()
declare ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p1.i32(ptr addrspace(1), i16, i32, i32)
declare i32 @llvm.amdgcn.raw.ptr.buffer.load.i32(ptr addrspace(8), i32, i32, i32 immarg)
declare void @llvm.amdgcn.raw.ptr.buffer.store.i32(i32, ptr addrspace(8), i32, i32, i32 immarg)
declare i32 @llvm.amdgcn.raw.ptr.buffer.atomic.add.i32(i32, ptr addrspace(8), i32, i32, i32 immarg)
