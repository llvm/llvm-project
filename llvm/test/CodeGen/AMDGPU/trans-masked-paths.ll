; RUN: llc -mtriple=amdgpu12.50 -global-isel=1 -verify-machineinstrs %s -o - | FileCheck %s

; The second mask can suppress the only intervening VALU.
; CHECK-LABEL: second_mask:
; CHECK: v_rcp_f32
; CHECK: s_cbranch_execz
; CHECK: s_mov_b32 exec_lo, -1
; CHECK-NEXT: v_nop
; CHECK-NEXT: v_add_f32
; The caller can immediately use the returned register.
; CHECK-LABEL: fn:
; CHECK: v_rcp_f32
; CHECK: s_cbranch_execz
; CHECK: s_or_b32 exec_lo
; CHECK-NEXT: v_nop
; CHECK-NEXT: s_set_pc_i64

@lds = internal addrspace(3) global [32 x i32] poison, align 4
declare i32 @llvm.amdgcn.workitem.id.x()
declare i1 @llvm.amdgcn.inverse.ballot.i32(i32)
declare float @llvm.amdgcn.rcp.f32(float)
declare void @llvm.write_register.i32(metadata, i32)
define amdgpu_kernel void @second_mask(ptr addrspace(1) %q, i32 %s, i32 %mask2) "amdgpu-flat-work-group-size"="32,32" {
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %in = getelementptr float, ptr addrspace(1) %q, i32 %id
  %x = load float, ptr addrspace(1) %in
  %mask = xor i32 %s, 1
  %cond = call i1 @llvm.amdgcn.inverse.ballot.i32(i32 %mask)
  %t = call float @llvm.amdgcn.rcp.f32(float %x)
  br i1 %cond, label %body, label %end
body:
  %u = fadd float %t, 1.0
  br label %end
end:
  %o = phi float [ %t, %0 ], [ %u, %body ]
  call void @llvm.write_register.i32(metadata !1, i32 %mask2)
  %y = xor i32 %s, %id
  %p = getelementptr i32, ptr addrspace(3) @lds, i32 %id
  store volatile i32 %y, ptr addrspace(3) %p
  call void @llvm.write_register.i32(metadata !1, i32 -1)
  %result = fadd float %o, 2.0
  store float %result, ptr addrspace(1) %in
  ret void
}
!1 = !{!"exec_lo"}

define internal float @fn(float %x, i32 inreg %mask) noinline {
  %cond = call i1 @llvm.amdgcn.inverse.ballot.i32(i32 %mask)
  %t = call float @llvm.amdgcn.rcp.f32(float %x)
  br i1 %cond, label %body, label %end
body:
  %u = fadd float %t, 1.0
  br label %end
end:
  %o = phi float [ %t, %0 ], [ %u, %body ]
  ret float %o
}
define amdgpu_kernel void @k(ptr addrspace(1) %q, i32 %s) {
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %in = getelementptr float, ptr addrspace(1) %q, i32 %id
  %x = load float, ptr addrspace(1) %in
  %t = call float @fn(float %x, i32 inreg %s)
  %u = fadd float %t, 2.0
  store float %u, ptr addrspace(1) %in
  ret void
}

; A logical mask operation can write EXEC directly.
; CHECK-LABEL: and_mask:
; CHECK: v_rcp_f32
; CHECK: s_and_b32 exec_lo
; CHECK: s_mov_b32 exec_lo, -1
; CHECK-NEXT: v_nop
; CHECK-NEXT: v_add_f32
declare i32 @llvm.read_register.i32(metadata)
define amdgpu_kernel void @and_mask(ptr addrspace(1) %q, i32 %s, i32 %mask2) "amdgpu-flat-work-group-size"="32,32" {
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %in = getelementptr float, ptr addrspace(1) %q, i32 %id
  %x = load float, ptr addrspace(1) %in
  %mask = xor i32 %s, 1
  %cond = call i1 @llvm.amdgcn.inverse.ballot.i32(i32 %mask)
  %t = call float @llvm.amdgcn.rcp.f32(float %x)
  br i1 %cond, label %body, label %end
body:
  %u = fadd float %t, 1.0
  br label %end
end:
  %o = phi float [ %t, %0 ], [ %u, %body ]
  %cur = call i32 @llvm.read_register.i32(metadata !1)
  %tmp = and i32 %cur, %mask2
  call void @llvm.write_register.i32(metadata !1, i32 %tmp)
  %y = xor i32 %s, %id
  %p = getelementptr i32, ptr addrspace(3) @lds, i32 %id
  store volatile i32 %y, ptr addrspace(3) %p
  call void @llvm.write_register.i32(metadata !1, i32 -1)
  %result = fadd float %o, 2.0
  store float %result, ptr addrspace(1) %in
  ret void
}
