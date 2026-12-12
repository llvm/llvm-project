; RUN: llc -mtriple=amdgpu11.00 -global-isel=0 -verify-machineinstrs %s -o - | FileCheck %s
; RUN: llc -mtriple=amdgpu11.00 -global-isel=1 -verify-machineinstrs %s -o - | FileCheck %s

; An empty mask can suppress the LDS store as well as the first wait.
; CHECK-LABEL: empty_store:
; CHECK: v_rcp_f32
; CHECK: s_cbranch_execz
; CHECK: s_cbranch_execz
; CHECK: s_waitcnt_depctr depctr_va_vdst(0)

@empty_store_lds = internal addrspace(3) global [1024 x i8] poison, align 4
declare i32 @llvm.amdgcn.permlane16.i32(i32, i32, i32, i32, i1 immarg, i1 immarg)
declare i32 @llvm.amdgcn.workitem.id.x()
declare float @llvm.amdgcn.rcp.f32(float)

define amdgpu_kernel void @empty_store(ptr addrspace(1) %q) {
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %in = getelementptr float, ptr addrspace(1) %q, i32 %id
  %x = load float, ptr addrspace(1) %in
  %cond = fcmp olt float %x, 1.0
  %t = call float @llvm.amdgcn.rcp.f32(float %x)
  br i1 %cond, label %body, label %end
body:
  %ti0 = fadd float %t, 1.0
  %ti = bitcast float %ti0 to i32
  %ri = call i32 @llvm.amdgcn.permlane16.i32(i32 poison, i32 %ti, i32 1, i32 0, i1 false, i1 true)
  %u = bitcast i32 %ri to float
  br label %end
end:
  %o = phi float [ %t, %0 ], [ %u, %body ]
  %third = fcmp ogt float %x, 8.0
  br i1 %third, label %body2, label %end2
body2:
  %idbyte = trunc i32 %id to i8
  %a = getelementptr i8, ptr addrspace(3) @empty_store_lds, i32 %id
  store volatile i8 %idbyte, ptr addrspace(3) %a
  br label %end2
end2:
  %result = fadd float %o, %x
  store float %result, ptr addrspace(1) %in
  ret void
}


; The caller can immediately read the TRANS result.
; CHECK-LABEL: returned_fn:
; CHECK: v_rcp_f32
; CHECK: s_cbranch_execz
; CHECK: s_waitcnt_depctr depctr_va_vdst(0)
; CHECK: s_waitcnt_depctr depctr_va_vdst(0)
; CHECK-NEXT: s_setpc_b64

declare i1 @llvm.amdgcn.inverse.ballot.i32(i32)
define internal float @returned_fn(float %x) noinline {
  %cond = fcmp olt float %x, 1.0
  %t = call float @llvm.amdgcn.rcp.f32(float %x)
  br i1 %cond, label %body, label %end
body:
  %ti0 = fadd float %t, 1.0
  %ti = bitcast float %ti0 to i32
  %ri = call i32 @llvm.amdgcn.permlane16.i32(i32 poison, i32 %ti, i32 1, i32 0, i1 false, i1 true)
  %u = bitcast i32 %ri to float
  br label %end
end:
  %o = phi float [ %t, %0 ], [ %u, %body ]
  ret float %o
}
define amdgpu_kernel void @returned(ptr addrspace(1) %q ) {
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %in = getelementptr float, ptr addrspace(1) %q, i32 %id
  %x = load float, ptr addrspace(1) %in
  %t = call float @returned_fn(float %x)
  %u = fadd float %t, 2.0
  store float %u, ptr addrspace(1) %in
  ret void
}
