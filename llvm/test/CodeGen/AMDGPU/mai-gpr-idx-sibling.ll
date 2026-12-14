; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa -global-isel -verify-machineinstrs %s -o - | FileCheck %s
; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa -global-isel -enable-subreg-liveness=false -verify-machineinstrs %s -o - | FileCheck %s

; A mask on the other half of the index pair can implicitly define
; the whole tuple. It leaves the index itself unbounded.
; CHECK-LABEL: dot_read_sibling:
; CHECK: v_dot4c
; CHECK: s_set_gpr_idx_on {{.*}}, gpr_idx(SRC0)
; CHECK-NEXT: s_nop 1
; CHECK-NEXT: v_mov_b32
define amdgpu_kernel void @dot_read_sibling(ptr addrspace(1) %p, i32 %x, i32 %aux, i64 %ref) {
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %ip = getelementptr <4 x i32>, ptr addrspace(1) %p, i32 %lane
  %v = load <4 x i32>, ptr addrspace(1) %ip, align 16
  %a = extractelement <4 x i32> %v, i32 0
  %b = extractelement <4 x i32> %v, i32 3
  %masked = and i32 %aux, 1
  %t1 = insertelement <2 x i32> poison, i32 %x, i32 0
  %t2 = insertelement <2 x i32> %t1, i32 %masked, i32 1
  %wb = bitcast <2 x i32> %t2 to i64
  %cond = icmp eq i64 %wb, %ref
  %ff = select i1 %cond, i32 %a, i32 %b
  %c = call i32 @llvm.amdgcn.sdot4(i32 %b, i32 %ff, i32 %b, i1 false)
  %q = insertelement <4 x i32> %v, i32 %c, i32 3
  %r = extractelement <4 x i32> %q, i32 %x
  store i32 %r, ptr addrspace(1) %ip
  ret void
}
