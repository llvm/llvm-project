; RUN: llc -mtriple=amdgpu6.00 < %s | FileCheck -check-prefixes=GCN,SICI %s
; RUN: llc -mtriple=amdgpu7.04 < %s | FileCheck -check-prefixes=GCN,SICI %s
; RUN: llc -mtriple=amdgpu8.02 -mattr=-flat-for-global < %s | FileCheck -check-prefixes=GCN,VI %s
; RUN: llc -mtriple=amdgpu13.10 < %s | FileCheck -check-prefix=GFX13 %s

; GCN-LABEL: {{^}}reduce_i64_load_align_4_width_to_i32:
; GCN: {{buffer|flat}}_load_dword [[VAL:v[0-9]+]]
; GCN: v_and_b32_e32 v{{[0-9]+}}, 0x12d687, [[VAL]]
; GCN: buffer_store_dwordx2
; GFX13-LABEL: {{^}}reduce_i64_load_align_4_width_to_i32:
; GFX13: global_load_b32 [[VAL:v[0-9]+]]
; GFX13: v_and_b32_e32 v{{[0-9]+}}, 0x12d687, [[VAL]]
; GFX13: global_store_b64
define amdgpu_kernel void @reduce_i64_load_align_4_width_to_i32(ptr addrspace(1) %out, ptr addrspace(1) %in) #0 {
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %in.tid = getelementptr inbounds i64, ptr addrspace(1) %in, i32 %tid
  %a = load i64, ptr addrspace(1) %in.tid, align 4
  %and = and i64 %a, 1234567
  store i64 %and, ptr addrspace(1) %out, align 8
  ret void
}

; GCN-LABEL: {{^}}reduce_i64_align_4_bitcast_v2i32_elt0:
; GCN: {{buffer|flat}}_load_dword [[VAL:v[0-9]+]]
; GCN: buffer_store_dword [[VAL]]
; GFX13-LABEL: {{^}}reduce_i64_align_4_bitcast_v2i32_elt0:
; GFX13: global_load_b32 [[VAL:v[0-9]+]], v{{[0-9]+}}, s{{\[[0-9]+:[0-9]+\]}}{{$}}
; GFX13: global_store_b32 v{{[0-9]+}}, [[VAL]]
define amdgpu_kernel void @reduce_i64_align_4_bitcast_v2i32_elt0(ptr addrspace(1) %out, ptr addrspace(1) %in) #0 {
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %in.tid = getelementptr inbounds i64, ptr addrspace(1) %in, i32 %tid
  %a = load i64, ptr addrspace(1) %in.tid, align 4
  %vec = bitcast i64 %a to <2 x i32>
  %elt0 = extractelement <2 x i32> %vec, i32 0
  store i32 %elt0, ptr addrspace(1) %out
  ret void
}

; GCN-LABEL: {{^}}reduce_i64_align_4_bitcast_v2i32_elt1:
; SICI: buffer_load_dword [[VAL:v[0-9]+]], v{{\[[0-9]+:[0-9]+\]}}, s{{\[[0-9]+:[0-9]+\]}}, 0 addr64 offset:4
; VI: v_add_u32_e32 v{{[0-9]+}}, vcc, 4, v{{[0-9]+}}
; VI: flat_load_dword [[VAL:v[0-9]+]]
; GCN: buffer_store_dword [[VAL]]
; GFX13-LABEL: {{^}}reduce_i64_align_4_bitcast_v2i32_elt1:
; GFX13: global_load_b32 [[VAL:v[0-9]+]], v{{[0-9]+}}, s{{\[[0-9]+:[0-9]+\]}} offset:4
; GFX13: global_store_b32 v{{[0-9]+}}, [[VAL]]
define amdgpu_kernel void @reduce_i64_align_4_bitcast_v2i32_elt1(ptr addrspace(1) %out, ptr addrspace(1) %in) #0 {
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %in.tid = getelementptr inbounds i64, ptr addrspace(1) %in, i32 %tid
  %a = load i64, ptr addrspace(1) %in.tid, align 4
  %vec = bitcast i64 %a to <2 x i32>
  %elt0 = extractelement <2 x i32> %vec, i32 1
  store i32 %elt0, ptr addrspace(1) %out
  ret void
}

; The nonnull cast only needs the low half of the loaded pointer.
; GCN-LABEL: {{^}}reduce_ptr_load_nonnull_addrspacecast:
; GCN: {{buffer|flat}}_load_dword v0
; GFX13-LABEL: {{^}}reduce_ptr_load_nonnull_addrspacecast:
; GFX13: global_load_b32 v0, v[0:1], off
define ptr addrspace(3) @reduce_ptr_load_nonnull_addrspacecast(ptr addrspace(1) %p) #0 {
  %flat = load ptr, ptr addrspace(1) %p, !nonnull !0
  %local = addrspacecast ptr %flat to ptr addrspace(3)
  ret ptr addrspace(3) %local
}

attributes #0 = { nounwind }

!0 = !{}
