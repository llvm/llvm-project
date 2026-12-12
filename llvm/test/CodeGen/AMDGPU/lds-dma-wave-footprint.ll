; RUN: llc -mtriple=amdgpu9.50 -verify-machineinstrs -stop-after=finalize-isel %s -o - | FileCheck %s
; RUN: llc -mtriple=amdgpu9.50 -global-isel -verify-machineinstrs -stop-after=finalize-isel %s -o - | FileCheck %s

; The load describes one lane. The store is strided and lanes may be masked.

; CHECK-LABEL: name: global_byte
; CHECK: GLOBAL_LOAD_
; CHECK-SAME: load ({{[si]}}8)
; CHECK-SAME: store unknown-size into %ir.{{[a-z0-9.]+}},
; CHECK-SAME: addrspace 3)
define amdgpu_kernel void @global_byte(ptr addrspace(1) %src, ptr addrspace(3) %lds) {
  call void @llvm.amdgcn.global.load.lds(ptr addrspace(1) %src, ptr addrspace(3) %lds, i32 1, i32 16, i32 0)
  ret void
}

; CHECK-LABEL: name: buffer_byte
; CHECK: BUFFER_LOAD_
; CHECK-SAME: load ({{[si]}}8)
; CHECK-SAME: store unknown-size into %ir.{{[a-z0-9.]+}},
; CHECK-SAME: addrspace 3)
define amdgpu_kernel void @buffer_byte(<4 x i32> %src, ptr addrspace(3) %lds) {
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %src, ptr addrspace(3) %lds, i32 1, i32 0, i32 0, i32 16, i32 0)
  ret void
}

; CHECK-LABEL: name: global_short
; CHECK: GLOBAL_LOAD_
; CHECK-SAME: load ({{[si]}}16)
; CHECK-SAME: store unknown-size into %ir.{{[a-z0-9.]+}},
; CHECK-SAME: addrspace 3)
define amdgpu_kernel void @global_short(ptr addrspace(1) %src, ptr addrspace(3) %lds) {
  call void @llvm.amdgcn.global.load.lds(ptr addrspace(1) %src, ptr addrspace(3) %lds, i32 2, i32 16, i32 0)
  ret void
}

; CHECK-LABEL: name: buffer_short
; CHECK: BUFFER_LOAD_
; CHECK-SAME: load ({{[si]}}16)
; CHECK-SAME: store unknown-size into %ir.{{[a-z0-9.]+}},
; CHECK-SAME: addrspace 3)
define amdgpu_kernel void @buffer_short(<4 x i32> %src, ptr addrspace(3) %lds) {
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %src, ptr addrspace(3) %lds, i32 2, i32 0, i32 0, i32 16, i32 0)
  ret void
}

; CHECK-LABEL: name: global_dwordx3
; CHECK: GLOBAL_LOAD_
; CHECK-SAME: load ({{[si]}}96)
; CHECK-SAME: store unknown-size into %ir.{{[a-z0-9.]+}},
; CHECK-SAME: addrspace 3)
define amdgpu_kernel void @global_dwordx3(ptr addrspace(1) %src, ptr addrspace(3) %lds) {
  call void @llvm.amdgcn.global.load.lds(ptr addrspace(1) %src, ptr addrspace(3) %lds, i32 12, i32 16, i32 0)
  ret void
}

; CHECK-LABEL: name: buffer_dwordx3
; CHECK: BUFFER_LOAD_
; CHECK-SAME: load ({{[si]}}96)
; CHECK-SAME: store unknown-size into %ir.{{[a-z0-9.]+}},
; CHECK-SAME: addrspace 3)
define amdgpu_kernel void @buffer_dwordx3(<4 x i32> %src, ptr addrspace(3) %lds) {
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %src, ptr addrspace(3) %lds, i32 12, i32 0, i32 0, i32 16, i32 0)
  ret void
}
