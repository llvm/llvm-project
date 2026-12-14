; RUN: llc -mtriple=amdgpu12.50 -global-isel=0 -verify-machineinstrs %s -o - | FileCheck %s
; RUN: llc -mtriple=amdgpu12.50 -global-isel=1 -verify-machineinstrs %s -o - | FileCheck %s

; The caller writes the other half of the packed result.
; CHECK-LABEL: half_return_fn:
; CHECK: v_sqrt_f16
; CHECK: s_cbranch_execz
; CHECK: s_or_b32 exec_lo
; CHECK: s_wait_alu depctr_va_vdst(0)
; CHECK: s_set_pc_i64

@half_return_lds = internal addrspace(3) global [1024 x half] poison, align 2
declare i1 @llvm.amdgcn.inverse.ballot.i32(i32)
declare half @llvm.amdgcn.sqrt.f16(half)
define internal <2 x half> @half_return_fn(<2 x half> %x, i32 inreg %mask) noinline {
  %cond = call i1 @llvm.amdgcn.inverse.ballot.i32(i32 %mask)
  %x0 = extractelement <2 x half> %x, i32 0
  %x1 = extractelement <2 x half> %x, i32 1
  %t = call half @llvm.amdgcn.sqrt.f16(half %x0)
  br i1 %cond, label %body, label %end
body:
  %u = fadd half %t, 1.0
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %p = getelementptr half, ptr addrspace(3) @half_return_lds, i32 %id
  store volatile half %u, ptr addrspace(3) %p
  br label %end
end:
  %o = phi half [ %x1, %0 ], [ %u, %body ]
  %a = insertelement <2 x half> poison, half %t, i32 0
  %b = insertelement <2 x half> %a, half %o, i32 1
  ret <2 x half> %b
}

declare i32 @llvm.amdgcn.workitem.id.x()
define amdgpu_kernel void @half_return(ptr addrspace(1) %in, i32 %m) {
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %p = getelementptr <2 x half>, ptr addrspace(1) %in, i32 %id
  %h = load <2 x half>, ptr addrspace(1) %p
  %a = call <2 x half> @half_return_fn(<2 x half> %h, i32 inreg %m)
  %b = extractelement <2 x half> %a, i32 1
  %q = fadd half %b, 2.0
  %c = insertelement <2 x half> %a, half %q, i32 1
  store <2 x half> %c, ptr addrspace(1) %p
  ret void
}

; The last issuing VALU in the callee can be CMPX.
; CHECK-LABEL: permute_caller:
; CHECK: s_swap_pc_i64
; CHECK: v_mov_b32_e32 v0, v0
; CHECK-NEXT: v_permlane16_b32

@permute_caller_lds = internal addrspace(3) global [32 x i32] poison, align 4
declare i32 @llvm.amdgcn.permlane16(i32, i32, i32, i32, i1, i1)
define internal i32 @permute_caller_fn(i32 %x, ptr addrspace(3) %p) noinline {
  %c = icmp slt i32 %x, 0
  br i1 %c, label %neg, label %end
neg:
  %y = sub i32 0, %x
  store volatile i32 %y, ptr addrspace(3) %p
  br label %end
end:
  %o = phi i32 [%x, %0], [%y, %neg]
  ret i32 %o
}
define amdgpu_kernel void @permute_caller(ptr addrspace(1) %out, ptr addrspace(1) %in) "amdgpu-flat-work-group-size"="32,32" {
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %ap = getelementptr i32, ptr addrspace(1) %in, i32 %id
  %op = getelementptr i32, ptr addrspace(1) %out, i32 %id
  %x = load i32, ptr addrspace(1) %ap
  %lp = getelementptr i32, ptr addrspace(3) @permute_caller_lds, i32 %id
  %v = call i32 @permute_caller_fn(i32 %x, ptr addrspace(3) %lp)
  %r = call i32 @llvm.amdgcn.permlane16(i32 %v, i32 %v, i32 0, i32 0, i1 true, i1 false)
  store i32 %r, ptr addrspace(1) %op
  ret void
}

; The saved entry mask is nonempty. Count the intervening adds.
; CHECK-LABEL: whole_wave:
; CHECK: s_or_saveexec_b32
; CHECK: s_mov_b32 exec_lo,
; CHECK: v_wmma
; CHECK-NOT: v_nop
; CHECK: s_endpgm

declare float @llvm.amdgcn.strict.wwm.f32(float)
define amdgpu_kernel void @whole_wave(ptr addrspace(1) %p, float %v, ptr addrspace(1) %pin, ptr addrspace(1) %pout) "amdgpu-flat-work-group-size"="32,32" {
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %q = getelementptr float, ptr addrspace(1) %p, i32 %id
  %y = load float, ptr addrspace(1) %q
  %t = fmul float %y, %v
  %u0 = call float @llvm.amdgcn.strict.wwm.f32(float %t)
  %p2 = getelementptr <8 x i32>, ptr addrspace(1) %pin, i32 %id
  %a = load <8 x i32>, ptr addrspace(1) %p2, align 16
  %w = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x64.fp8.fp8.v8f32.v8i32(<8 x i32> %a, <8 x i32> %a, i16 0, <8 x float> zeroinitializer, i1 false, i1 true)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %u1 = fadd float %u0, %y
  %u2 = fadd float %u1, %y
  %u3 = fadd float %u2, %y
  %u4 = fadd float %u3, %y
  %u5 = fadd float %u4, %y
  %u6 = fadd float %u5, %y
  %u7 = fadd float %u6, %y
  %u8 = fadd float %u7, %y
  %w0 = extractelement <8 x float> %w, i32 0
  %r = fadd float %u8, %w0
  store float %r, ptr addrspace(1) %q
  %p3 = getelementptr <8 x float>, ptr addrspace(1) %pout, i32 %id
  store <8 x float> %w, ptr addrspace(1) %p3, align 16
  ret void
}

; The masked index only reaches the matrix input.
; CHECK-LABEL: index:
; CHECK: v_wmma_i32
; CHECK-NOT: v_nop
; CHECK: v_movrels

declare <8 x i32> @llvm.amdgcn.wmma.i32.16x16x64.iu8.v8i32.v8i32(i1, <8 x i32>, i1, <8 x i32>, <8 x i32>, i1, i1, i1)
define amdgpu_kernel void @index(ptr addrspace(1) %src, ptr addrspace(1) %dst, ptr addrspace(1) %dst2, i32 %idx) {
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %in = getelementptr <8 x i32>, ptr addrspace(1) %src, i32 %id
  %out = getelementptr <16 x i32>, ptr addrspace(1) %dst, i32 %id
  %out2 = getelementptr i32, ptr addrspace(1) %dst2, i32 %id
  %a = load <8 x i32>, ptr addrspace(1) %in, align 32
  %i = and i32 %idx, 7
  %b = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x64.iu8.v8i32.v8i32(i1 false, <8 x i32> %a, i1 false, <8 x i32> %a, <8 x i32> zeroinitializer, i1 false, i1 false, i1 false)
  %both = shufflevector <8 x i32> %a, <8 x i32> %b, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  %value = extractelement <16 x i32> %both, i32 %i
  store <16 x i32> %both, ptr addrspace(1) %out, align 32
  store i32 %value, ptr addrspace(1) %out2
  ret void
}
