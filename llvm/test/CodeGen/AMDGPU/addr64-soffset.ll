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
declare i32 @llvm.amdgcn.workitem.id.x()
declare ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p1.i32(ptr addrspace(1), i16, i32, i32)
declare i32 @llvm.amdgcn.raw.ptr.buffer.load.i32(ptr addrspace(8), i32, i32, i32 immarg)
