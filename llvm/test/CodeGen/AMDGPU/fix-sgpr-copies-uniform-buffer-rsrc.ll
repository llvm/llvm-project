; RUN: llc -mtriple=amdgpu8.02-amd-amdhsa -verify-machineinstrs < %s | FileCheck %s

; The store may alias the table, forcing a uniform VMEM load. On GFX8 the
; sign extension uses two copies of the same value. Moving either to VALU
; puts the buffer load in a waterfall.
; CHECK-LABEL: uniform_rsrc:
; CHECK: flat_load_dword
; CHECK: buffer_load_dword
; CHECK-NOT: s_cbranch_execnz
; CHECK: s_endpgm
define amdgpu_kernel void @uniform_rsrc(ptr addrspace(1) %table, ptr addrspace(1) %blocks, ptr addrspace(1) %out, i64 %stride) {
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %dst = getelementptr i32, ptr addrspace(1) %out, i32 %tid
  store i32 %tid, ptr addrspace(1) %dst
  %id = load i32, ptr addrspace(1) %table
  %wide = sext i32 %id to i64
  %offset = mul i64 %wide, %stride
  %block = getelementptr i32, ptr addrspace(1) %blocks, i64 %offset
  %rsrc = call ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p1.i32(ptr addrspace(1) %block, i16 0, i32 -1, i32 822099968)
  %voffset = shl i32 %tid, 2
  %x = call i32 @llvm.amdgcn.raw.ptr.buffer.load.i32(ptr addrspace(8) %rsrc, i32 %voffset, i32 0, i32 0)
  store i32 %x, ptr addrspace(1) %dst
  ret void
}

declare i32 @llvm.amdgcn.workitem.id.x()
declare ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p1.i32(ptr addrspace(1), i16, i32, i32)
declare i32 @llvm.amdgcn.raw.ptr.buffer.load.i32(ptr addrspace(8), i32, i32, i32 immarg)
