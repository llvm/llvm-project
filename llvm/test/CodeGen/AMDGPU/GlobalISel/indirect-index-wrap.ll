; RUN: llc -mtriple=amdgpu12.50-amd-amdhsa -global-isel -verify-machineinstrs %s -o - | FileCheck %s

; With idx = -7, element 1 is in bounds. M0 must hold the sum.
declare i32 @llvm.amdgcn.workitem.id.x()

; CHECK-LABEL: read:
; CHECK: s_add{{.*}} m0, {{.*}}8
; CHECK: v_movrels_b32
define amdgpu_kernel void @read(ptr addrspace(1) %in, ptr addrspace(1) %out, i32 %idx) {
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %ip = getelementptr <16 x i32>, ptr addrspace(1) %in, i32 %lane
  %vec = load volatile <16 x i32>, ptr addrspace(1) %ip, align 16
  %i = add i32 %idx, 8
  %v = extractelement <16 x i32> %vec, i32 %i
  %op = getelementptr i32, ptr addrspace(1) %out, i32 %lane
  store i32 %v, ptr addrspace(1) %op
  ret void
}

; CHECK-LABEL: write:
; CHECK: s_add{{.*}} m0, {{.*}}8
; CHECK: v_movreld_b32
define amdgpu_kernel void @write(ptr addrspace(1) %in, ptr addrspace(1) %out, i32 %idx) {
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %ip = getelementptr <16 x i32>, ptr addrspace(1) %in, i32 %lane
  %vec = load volatile <16 x i32>, ptr addrspace(1) %ip, align 16
  %i = add nsw i32 %idx, 8
  %v = insertelement <16 x i32> %vec, i32 %lane, i32 %i
  %op = getelementptr <16 x i32>, ptr addrspace(1) %out, i32 %lane
  store <16 x i32> %v, ptr addrspace(1) %op, align 16
  ret void
}

; CHECK-LABEL: read_nuw:
; CHECK-NOT: s_add{{.*}} m0,
; CHECK: v_movrels_b32_e32 v0, v8
define amdgpu_kernel void @read_nuw(ptr addrspace(1) %in, ptr addrspace(1) %out, i32 %idx) {
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %ip = getelementptr <16 x i32>, ptr addrspace(1) %in, i32 %lane
  %vec = load volatile <16 x i32>, ptr addrspace(1) %ip, align 16
  %i = add nuw i32 %idx, 8
  %v = extractelement <16 x i32> %vec, i32 %i
  %op = getelementptr i32, ptr addrspace(1) %out, i32 %lane
  store i32 %v, ptr addrspace(1) %op
  ret void
}

; CHECK-LABEL: read_masked:
; CHECK-NOT: s_add{{.*}} m0,
; CHECK: v_movrels_b32_e32 v0, v8
define amdgpu_kernel void @read_masked(ptr addrspace(1) %in, ptr addrspace(1) %out, i32 %idx) {
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %ip = getelementptr <16 x i32>, ptr addrspace(1) %in, i32 %lane
  %vec = load volatile <16 x i32>, ptr addrspace(1) %ip, align 16
  %i = and i32 %idx, 7
  %masked = add i32 %i, 8
  %v = extractelement <16 x i32> %vec, i32 %masked
  %op = getelementptr i32, ptr addrspace(1) %out, i32 %lane
  store i32 %v, ptr addrspace(1) %op
  ret void
}

; CHECK-LABEL: read_ptr:
; CHECK: s_add{{.*}} m0, {{.*}}8
; CHECK: v_movrels_b32_e32 v0, v0
define amdgpu_kernel void @read_ptr(ptr addrspace(1) %in, ptr addrspace(1) %out, ptr addrspace(3) %p) {
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %ip = getelementptr <16 x i32>, ptr addrspace(1) %in, i32 %lane
  %vec = load volatile <16 x i32>, ptr addrspace(1) %ip, align 16
  %q = getelementptr i8, ptr addrspace(3) %p, i32 8
  %i = ptrtoint ptr addrspace(3) %q to i32
  %v = extractelement <16 x i32> %vec, i32 %i
  %op = getelementptr i32, ptr addrspace(1) %out, i32 %lane
  store i32 %v, ptr addrspace(1) %op
  ret void
}
