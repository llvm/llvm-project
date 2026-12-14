; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa -global-isel -verify-machineinstrs %s -o - | FileCheck %s

; M0 can select a matrix or dot result in the upper part of the tuple.

; CHECK-LABEL: mfma_read:
; CHECK: v_mfma
; CHECK: s_set_gpr_idx_on {{.*}}, gpr_idx(SRC0)
; CHECK-NEXT: s_nop 7
; CHECK-NEXT: s_nop 0
; CHECK-NEXT: v_mov_b32
define amdgpu_kernel void @mfma_read(ptr addrspace(1) %p, i32 %x) {
  %a = call i32 @llvm.amdgcn.workitem.id.x()
  %ip = getelementptr <4 x float>, ptr addrspace(1) %p, i32 %a
  %src = load <4 x float>, ptr addrspace(1) %ip, align 16
  %f = extractelement <4 x float> %src, i32 0
  %b = extractelement <4 x float> %src, i32 1
  %c = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x4f32(float %f, float %b, <4 x float> zeroinitializer, i32 0, i32 0, i32 0)
  %v = shufflevector <4 x float> %src, <4 x float> %c, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %r = extractelement <8 x float> %v, i32 %x
  store float %r, ptr addrspace(1) %ip
  ret void
}

; CHECK-LABEL: mfma_write:
; CHECK: v_mfma
; CHECK: s_set_gpr_idx_on {{.*}}, gpr_idx(DST)
; CHECK-NEXT: s_nop 7
; CHECK-NEXT: s_nop 0
; CHECK-NEXT: v_mov_b32
define amdgpu_kernel void @mfma_write(ptr addrspace(1) %p, i32 %x) {
  %a = call i32 @llvm.amdgcn.workitem.id.x()
  %ip = getelementptr <8 x float>, ptr addrspace(1) %p, i32 %a
  %src = load <4 x float>, ptr addrspace(1) %ip, align 16
  %f = extractelement <4 x float> %src, i32 0
  %b = extractelement <4 x float> %src, i32 1
  %c = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x4f32(float %f, float %b, <4 x float> zeroinitializer, i32 0, i32 0, i32 0)
  %v = shufflevector <4 x float> %src, <4 x float> %c, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %r = insertelement <8 x float> %v, float %f, i32 %x
  store <8 x float> %r, ptr addrspace(1) %ip
  ret void
}

; CHECK-LABEL: dot_read:
; CHECK: v_dot
; CHECK: s_set_gpr_idx_on {{.*}}, gpr_idx(SRC0)
; CHECK-NEXT: s_nop 1
; CHECK-NEXT: v_mov_b32
define amdgpu_kernel void @dot_read(ptr addrspace(1) %p, i32 %x) {
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %ip = getelementptr <2 x i32>, ptr addrspace(1) %p, i32 %lane
  %v = load <2 x i32>, ptr addrspace(1) %ip, align 8
  %a = extractelement <2 x i32> %v, i32 0
  %b = extractelement <2 x i32> %v, i32 1
  %c = call i32 @llvm.amdgcn.sdot4(i32 %b, i32 %a, i32 %b, i1 false)
  %q = insertelement <2 x i32> %v, i32 %c, i32 1
  %r = extractelement <2 x i32> %q, i32 %x
  store i32 %r, ptr addrspace(1) %ip
  ret void
}

; CHECK-LABEL: dot_write:
; CHECK: v_dot
; CHECK: s_set_gpr_idx_on {{.*}}, gpr_idx(DST)
; CHECK-NEXT: s_nop 1
; CHECK-NEXT: v_mov_b32
define amdgpu_kernel void @dot_write(ptr addrspace(1) %p, i32 %x) {
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %ip = getelementptr <2 x i32>, ptr addrspace(1) %p, i32 %lane
  %v = load <2 x i32>, ptr addrspace(1) %ip, align 8
  %a = extractelement <2 x i32> %v, i32 0
  %b = extractelement <2 x i32> %v, i32 1
  %c = call i32 @llvm.amdgcn.sdot4(i32 %b, i32 %a, i32 %b, i1 false)
  %q = insertelement <2 x i32> %v, i32 %c, i32 1
  %r = insertelement <2 x i32> %q, i32 %a, i32 %x
  store <2 x i32> %r, ptr addrspace(1) %ip
  ret void
}

; CHECK-LABEL: mfma_src_c:
; CHECK: v_mfma_f32
; CHECK: s_set_gpr_idx_on {{.*}}, gpr_idx(DST)
; CHECK-NEXT: s_nop 1
; CHECK-NEXT: v_mov_b32
define amdgpu_kernel void @mfma_src_c(ptr addrspace(1) %p, i32 %x, ptr addrspace(1) %out) {
  %a = call i32 @llvm.amdgcn.workitem.id.x()
  %ip = getelementptr <8 x float>, ptr addrspace(1) %p, i32 %a
  %src = load <8 x float>, ptr addrspace(1) %ip, align 16
  %args = bitcast <8 x float> %src to <4 x i64>
  %f0 = extractelement <4 x i64> %args, i32 0
  %b0 = extractelement <4 x i64> %args, i32 1
  %f = bitcast i64 %f0 to <4 x half>
  %b = bitcast i64 %b0 to <4 x half>
  %cu = shufflevector <8 x float> %src, <8 x float> poison, <4 x i32> <i32 4,i32 5,i32 6,i32 7>
  %c = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16(<4 x half> %f, <4 x half> %b, <4 x float> %cu, i32 0, i32 0, i32 0)
  %r = insertelement <8 x float> %src, float 0.0, i32 %x
  store <8 x float> %r, ptr addrspace(1) %ip
  %op = getelementptr <4 x float>, ptr addrspace(1) %out, i32 %a
  store <4 x float> %c, ptr addrspace(1) %op
  ret void
}

; The paths through the join have different distances to the dot.
; CHECK-LABEL: join_dot:
; CHECK: v_dot
; CHECK: s_set_gpr_idx_on {{.*}}, gpr_idx(SRC0)
; CHECK-NEXT: s_nop 0
; CHECK-NEXT: v_mov_b32
define amdgpu_kernel void @join_dot(ptr addrspace(1) %p, i32 %x, i32 %t, i32 %u) {
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %ip = getelementptr <2 x i32>, ptr addrspace(1) %p, i32 %id
  %v = load <2 x i32>, ptr addrspace(1) %ip, align 8
  %a = extractelement <2 x i32> %v, i32 0
  %b = extractelement <2 x i32> %v, i32 1
  %c1 = icmp eq i32 %t, 0
  switch i32 %t, label %three [ i32 0, label %one i32 2, label %two ]
one:
  %c2 = icmp eq i32 %u, 1
  %h = select i1 %c2, i32 %t, i32 %x
  %f = call i32 @llvm.amdgcn.sdot4(i32 %h, i32 %a, i32 %b, i1 false)
  br i1 %c2, label %write, label %read
two:
  %c3 = icmp eq i32 %u, 0
  %l = select i1 %c3, i32 %x, i32 %t
  %g = mul i32 %l, %b
  br i1 %c3, label %write, label %read
three:
  %c5 = icmp ult i32 %u, 3
  %m = select i1 %c5, i32 %u, i32 %t
  %j = add i32 %m, %a
  br i1 %c5, label %write, label %read
read:
  %c = phi i32 [ %f, %one ], [ %g, %two ], [ %j, %three ]
  %q = insertelement <2 x i32> %v, i32 %c, i32 1
  %r = extractelement <2 x i32> %q, i32 %x
  store i32 %r, ptr addrspace(1) %ip
  ret void
write:
  %c4 = phi i32 [ %f, %one ], [ %g, %two ], [ %j, %three ]
  %q4 = insertelement <2 x i32> %v, i32 %c4, i32 1
  %r4 = insertelement <2 x i32> %q4, i32 19, i32 %x
  store <2 x i32> %r4, ptr addrspace(1) %ip
  ret void
}

; The index is limited to the part of the tuple before the MFMA result.
; CHECK-LABEL: bounded_mfma_read:
; CHECK: v_mfma
; CHECK: s_set_gpr_idx_on {{.*}}, gpr_idx(SRC0)
; CHECK-NEXT: v_mov_b32
define amdgpu_kernel void @bounded_mfma_read(ptr addrspace(1) %p, i32 %x) {
  %a = call i32 @llvm.amdgcn.workitem.id.x()
  %ip = getelementptr <4 x float>, ptr addrspace(1) %p, i32 %a
  %src = load <4 x float>, ptr addrspace(1) %ip, align 16
  %f = extractelement <4 x float> %src, i32 0
  %b = extractelement <4 x float> %src, i32 1
  %c = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x4f32(float %f, float %b, <4 x float> zeroinitializer, i32 0, i32 0, i32 0)
  %v = shufflevector <4 x float> %src, <4 x float> %c, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %index = and i32 %x, 3
  %r = extractelement <8 x float> %v, i32 %index
  %d = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x4f32(float %r, float %b, <4 x float> %c, i32 0, i32 0, i32 0)
  store <4 x float> %d, ptr addrspace(1) %ip
  ret void
}

; A folded index can still overwrite the last dword of the C input.
; CHECK-LABEL: mfma_src_c_3_nuw:
; CHECK: v_mfma
; CHECK: s_set_gpr_idx_on
; CHECK-NEXT: s_nop 0
; CHECK-NEXT: v_mov_b32_e32 v3, 0
define amdgpu_kernel void @mfma_src_c_3_nuw(ptr addrspace(1) %p, i32 %x, ptr addrspace(1) %out) {
  %a = call i32 @llvm.amdgcn.workitem.id.x()
  %ip = getelementptr <8 x float>, ptr addrspace(1) %p, i32 %a
  %src = load <8 x float>, ptr addrspace(1) %ip, align 16
  %args = bitcast <8 x float> %src to <4 x i64>
  %f0 = extractelement <4 x i64> %args, i32 0
  %b0 = extractelement <4 x i64> %args, i32 1
  %f = bitcast i64 %f0 to <4 x half>
  %b = bitcast i64 %b0 to <4 x half>
  %cu = shufflevector <8 x float> %src, <8 x float> poison, <4 x i32> <i32 0,i32 1,i32 2,i32 3>
  %c = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16(<4 x half> %f, <4 x half> %b, <4 x float> %cu, i32 0, i32 0, i32 0)
  %i = add nuw i32 %x, 3
  %r = insertelement <8 x float> %src, float 0.0, i32 %i
  store <8 x float> %r, ptr addrspace(1) %ip
  %op = getelementptr <4 x float>, ptr addrspace(1) %out, i32 %a
  store <4 x float> %c, ptr addrspace(1) %op
  ret void
}
; CHECK-LABEL: mfma_src_c_4_nuw:
; CHECK: v_mfma
; CHECK: s_set_gpr_idx_on
; CHECK-NEXT: v_mov_b32_e32 v4, 0
define amdgpu_kernel void @mfma_src_c_4_nuw(ptr addrspace(1) %p, i32 %x, ptr addrspace(1) %out) {
  %a = call i32 @llvm.amdgcn.workitem.id.x()
  %ip = getelementptr <8 x float>, ptr addrspace(1) %p, i32 %a
  %src = load <8 x float>, ptr addrspace(1) %ip, align 16
  %args = bitcast <8 x float> %src to <4 x i64>
  %f0 = extractelement <4 x i64> %args, i32 0
  %b0 = extractelement <4 x i64> %args, i32 1
  %f = bitcast i64 %f0 to <4 x half>
  %b = bitcast i64 %b0 to <4 x half>
  %cu = shufflevector <8 x float> %src, <8 x float> poison, <4 x i32> <i32 0,i32 1,i32 2,i32 3>
  %c = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16(<4 x half> %f, <4 x half> %b, <4 x float> %cu, i32 0, i32 0, i32 0)
  %i = add nuw i32 %x, 4
  %r = insertelement <8 x float> %src, float 0.0, i32 %i
  store <8 x float> %r, ptr addrspace(1) %ip
  %op = getelementptr <4 x float>, ptr addrspace(1) %out, i32 %a
  store <4 x float> %c, ptr addrspace(1) %op
  ret void
}
