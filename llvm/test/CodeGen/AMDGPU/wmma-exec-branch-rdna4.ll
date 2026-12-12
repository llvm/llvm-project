; RUN: llc -mtriple=amdgpu12.00 -verify-machineinstrs %s -o - | FileCheck %s
; RUN: llc -mtriple=amdgpu12.00 -global-isel=1 -verify-machineinstrs %s -o - | FileCheck %s

; WMMA writes inactive lanes even without the coexecution feature.
; CHECK-LABEL: k:
; CHECK: v_wmma_
; CHECK: s_cbranch_execz
; CHECK: v_nop
; CHECK-NEXT: v_wmma_
; CHECK-LABEL: conditional:
; CHECK: s_cbranch_execz
; CHECK: v_wmma_

@lds = internal addrspace(3) global [1024 x i32] poison, align 4
declare i1 @llvm.amdgcn.inverse.ballot.i32(i32)
declare i32 @llvm.amdgcn.workitem.id.x()
declare <8 x half> @llvm.amdgcn.wmma.f16.16x16x16.f16.v8f16.v8f16.v8f16.v8f16(<8 x half>, <8 x half>, <8 x half>, i1 immarg)
define amdgpu_kernel void @k(ptr addrspace(1) %in, ptr addrspace(1) %out, i32 %mask) {
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %p = getelementptr <8 x half>, ptr addrspace(1) %in, i32 %id
  %a = load <8 x half>, ptr addrspace(1) %p, align 16
  %inv = xor i32 %mask, 1
  %cond = call i1 @llvm.amdgcn.inverse.ballot.i32(i32 %inv)
  %d = call <8 x half> @llvm.amdgcn.wmma.f16.16x16x16.f16.v8f16.v8f16.v8f16.v8f16(<8 x half> %a, <8 x half> %a, <8 x half> zeroinitializer, i1 0)
  br i1 %cond, label %body, label %end
body:
  %tp = getelementptr i32, ptr addrspace(3) @lds, i32 %id
  %added = add i32 %id, 1
  store volatile i32 %added, ptr addrspace(3) %tp
  br label %end
end:
  %e = call <8 x half> @llvm.amdgcn.wmma.f16.16x16x16.f16.v8f16.v8f16.v8f16.v8f16(<8 x half> %d, <8 x half> %a, <8 x half> zeroinitializer, i1 0)
  %q = getelementptr <8 x half>, ptr addrspace(1) %out, i32 %id
  store <8 x half> %e, ptr addrspace(1) %q
  ret void
}

declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16.v8f16.v8f32(<8 x half>, <8 x half>, <8 x float>)

define <8 x float> @conditional(<8 x float> %c, <8 x half> %a, <8 x half> %b, i32 %pred) {
entry:
  %test = icmp ne i32 %pred, 0
  br i1 %test, label %do, label %join
do:
  %m = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16.v8f16.v8f32(<8 x half> %a, <8 x half> %b, <8 x float> %c)
  br label %join
join:
  %out = phi <8 x float> [ %m, %do ], [ %c, %entry ]
  ret <8 x float> %out
}

; Close the matrix window before returning to a dependent WMMA.
; CHECK-LABEL: matrix_return_fn:
; CHECK: v_wmma
; CHECK: s_cbranch_execz
; CHECK: v_wmma
; CHECK: v_nop
; CHECK-NEXT: s_setpc_b64

@matrix_return_lds = internal addrspace(3) global [1024 x i32] poison, align 4
define internal <8 x half> @matrix_return_fn(<8 x half> %a, i32 inreg %mask, ptr addrspace(3) %p) noinline {
  %cond = call i1 @llvm.amdgcn.inverse.ballot.i32(i32 %mask)
  %d = call <8 x half> @llvm.amdgcn.wmma.f16.16x16x16.f16.v8f16.v8f16.v8f16.v8f16(<8 x half> %a, <8 x half> %a, <8 x half> zeroinitializer, i1 0)
  br i1 %cond, label %body, label %end
body:
  %extra = call <8 x half> @llvm.amdgcn.wmma.f16.16x16x16.f16.v8f16.v8f16.v8f16.v8f16(<8 x half> %d, <8 x half> %d, <8 x half> zeroinitializer, i1 0)
  store volatile <8 x half> %extra, ptr addrspace(3) %p, align 16
  br label %end
end:
  ret <8 x half> %d
}
define amdgpu_kernel void @matrix_return(ptr addrspace(1) %in, ptr addrspace(1) %out, i32 %mask) {
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %p = getelementptr <8 x half>, ptr addrspace(1) %in, i32 %id
  %a = load <8 x half>, ptr addrspace(1) %p, align 16
  %tp = getelementptr <8 x half>, ptr addrspace(3) @matrix_return_lds, i32 %id
  %d = call <8 x half> @matrix_return_fn(<8 x half> %a, i32 inreg %mask, ptr addrspace(3) %tp)
  %e = call <8 x half> @llvm.amdgcn.wmma.f16.16x16x16.f16.v8f16.v8f16.v8f16.v8f16(<8 x half> %d, <8 x half> %d, <8 x half> zeroinitializer, i1 0)
  %q = getelementptr <8 x half>, ptr addrspace(1) %out, i32 %id
  store <8 x half> %e, ptr addrspace(1) %q
  ret void
}
