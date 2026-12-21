; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa < %s | FileCheck %s

define protected amdgpu_kernel void @test_valu(ptr addrspace(1) noalias noundef writeonly captures(none) %to.coerce, ptr addrspace(1) noalias noundef readonly captures(none) %from.coerce, i32 noundef %k, ptr addrspace(1) noundef writeonly captures(none) %ret.coerce, i32 noundef %length) local_unnamed_addr #0 {
; CHECK-LABEL: test_valu
; The inline asm counts as the last VALU of the leading group, so the SALU the
; barrier asks for next lands right after it.
; CHECK: ASMSTART
; CHECK: s_mul_i32
entry:
  %a0 = tail call i32 @llvm.amdgcn.workgroup.id.x()
  %mul = shl i32 %a0, 6
  %a1 = tail call i32 @llvm.amdgcn.workitem.id.x()
  %add = add i32 %mul, %a1
  %cmp = icmp slt i32 %add, %length
  br i1 %cmp, label %if.then, label %if.end

if.then:                                          ; preds = %entry
  %idx.ext = sext i32 %add to i64
  %add.ptr = getelementptr inbounds float, ptr addrspace(1) %to.coerce, i64 %idx.ext
  %mul4 = shl nsw i32 %add, 2
  %idx.ext5 = sext i32 %mul4 to i64
  %add.ptr6 = getelementptr inbounds float, ptr addrspace(1) %from.coerce, i64 %idx.ext5
  %a2 = load <4 x float>, ptr addrspace(1) %add.ptr6, align 16
  %a3 = extractelement <4 x float> %a2, i64 3
  %a4 = extractelement <4 x float> %a2, i64 0
  %a5 = tail call contract noundef float asm "v_add_f32_e32 $0, $1, $2", "=v,v,v"(float %a3, float %a4) #3
  %a6 = extractelement <4 x float> %a2, i64 1
  %a7 = extractelement <4 x float> %a2, i64 2
  %add7 = fadd contract float %a6, %a7
  %add8 = fadd contract float %a5, %add7
  store float %add8, ptr addrspace(1) %add.ptr, align 4
  %mul9 = mul nsw i32 %k, 3
  store i32 %mul9, ptr addrspace(1) %ret.coerce, align 4
  tail call void @llvm.amdgcn.sched.group.barrier(i32 2, i32 7, i32 0)
  tail call void @llvm.amdgcn.sched.group.barrier(i32 4, i32 1, i32 0)
  tail call void @llvm.amdgcn.sched.group.barrier(i32 2, i32 4, i32 0)
  br label %if.end

if.end:                                           ; preds = %if.then, %entry
  ret void
}

define protected amdgpu_kernel void @test_salu(ptr addrspace(1) noalias noundef writeonly captures(none) %to.coerce, ptr addrspace(1) noalias noundef readonly captures(none) %from.coerce, i32 noundef %k, ptr addrspace(1) noundef writeonly captures(none) %ret.coerce, i32 noundef %length) local_unnamed_addr #0 {
; CHECK-LABEL: test_salu
; CHECK: %bb.1
; CHECK-NEXT: s_load
; CHECK-NEXT: s_load
; CHECK-NEXT: s_waitcnt
; CHECK-NEXT: ASMSTART
entry:
  %a0 = tail call i32 @llvm.amdgcn.workgroup.id.x()
  %mul = shl i32 %a0, 6
  %a1 = tail call i32 @llvm.amdgcn.workitem.id.x()
  %add = add i32 %mul, %a1
  %cmp = icmp slt i32 %add, %length
  br i1 %cmp, label %if.then, label %if.end

if.then:                                          ; preds = %entry
  %idx.ext = sext i32 %add to i64
  %add.ptr = getelementptr inbounds float, ptr addrspace(1) %to.coerce, i64 %idx.ext
  %mul4 = shl nsw i32 %add, 2
  %idx.ext5 = sext i32 %mul4 to i64
  %add.ptr6 = getelementptr inbounds float, ptr addrspace(1) %from.coerce, i64 %idx.ext5
  %a2 = load <4 x float>, ptr addrspace(1) %add.ptr6, align 16
  %a3 = extractelement <4 x float> %a2, i64 3
  %a4 = extractelement <4 x float> %a2, i64 0
  %a5 = fadd contract float %a3, %a4
  %a6 = extractelement <4 x float> %a2, i64 1
  %a7 = extractelement <4 x float> %a2, i64 2
  %add7 = fadd contract float %a6, %a7
  %add8 = fadd contract float %a5, %add7
  store float %add8, ptr addrspace(1) %add.ptr, align 4
  %mul9 = tail call noundef i32 asm "s_mul_i32 $0, $1, 3", "=s,s"(i32 %k) #3
  store i32 %mul9, ptr addrspace(1) %ret.coerce, align 4
  tail call void @llvm.amdgcn.sched.group.barrier(i32 4, i32 1, i32 0)
  tail call void @llvm.amdgcn.sched.group.barrier(i32 2, i32 10, i32 0)
  br label %if.end

if.end:                                           ; preds = %if.then, %entry
  ret void
}

define protected amdgpu_kernel void @test_mfma(ptr addrspace(1) noalias noundef writeonly captures(none) %to.coerce, ptr addrspace(1) noalias noundef readonly captures(none) %from.coerce, i32 noundef %length) local_unnamed_addr #0 {
; CHECK-LABEL: test_mfma
; CHECK: v_add_f32_e32
; CHECK-NEXT: ;;#ASMSTART
; CHECK-NEXT: v_mfma_f64
; CHECK-NEXT: ;;#ASMEND
; CHECK: v_add_f32_e32
entry:
  %a0 = tail call i32 @llvm.amdgcn.workgroup.id.x()
  %mul = shl i32 %a0, 6
  %a1 = tail call i32 @llvm.amdgcn.workitem.id.x()
  %add = add i32 %mul, %a1
  %cmp = icmp slt i32 %add, %length
  br i1 %cmp, label %if.then, label %if.end

if.then:                                          ; preds = %entry
  %idx.ext = sext i32 %add to i64
  %add.ptr = getelementptr inbounds float, ptr addrspace(1) %to.coerce, i64 %idx.ext
  %mul3 = shl nsw i32 %add, 2
  %idx.ext4 = sext i32 %mul3 to i64
  %add.ptr5 = getelementptr inbounds float, ptr addrspace(1) %from.coerce, i64 %idx.ext4
  %a2 = load <2 x float>, ptr addrspace(1) %add.ptr5, align 16
  %a20 = add i64 %idx.ext4, 2
  %a21 = getelementptr inbounds float, ptr addrspace(1) %from.coerce, i64 %a20
  %a22 = load <2 x float>, ptr addrspace(1) %a21, align 16
  %a3 = extractelement <2 x float> %a22, i64 1
  %a4 = extractelement <2 x float> %a2, i64 0
  %a5.v = tail call contract noundef <2 x float> asm "v_mfma_f64_4x4x4f64 $0, $1, $2, 0", "=a,v,v"(<2 x float> %a2, <2 x float> %a22) #3
  %a5 = extractelement <2 x float> %a5.v, i64 0
  %a6 = extractelement <2 x float> %a2, i64 1
  %a7 = extractelement <2 x float> %a22, i64 0
  %add6 = fadd contract float %a6, %a7
  %add7 = fadd contract float %a5, %add6
  store float %add7, ptr addrspace(1) %add.ptr, align 4
  tail call void @llvm.amdgcn.sched.group.barrier(i32 16, i32 1, i32 0)
  tail call void @llvm.amdgcn.sched.group.barrier(i32 2, i32 9, i32 0)
  tail call void @llvm.amdgcn.sched.group.barrier(i32 16, i32 1, i32 0)
  tail call void @llvm.amdgcn.sched.group.barrier(i32 2, i32 1, i32 0)
  tail call void @llvm.amdgcn.sched.group.barrier(i32 8, i32 1, i32 0)
  tail call void @llvm.amdgcn.sched.group.barrier(i32 2, i32 1, i32 0)
  br label %if.end

if.end:                                           ; preds = %if.then, %entry
  ret void
}

@_ZZ16group4_sum_floatPfPKfE6cpymem = internal addrspace(3) global [8 x float] undef, align 16

define protected amdgpu_kernel void @test_ds(ptr addrspace(1) noalias noundef writeonly captures(none) %to.coerce, ptr addrspace(1) noalias noundef readonly captures(none) %from.coerce, i32 noundef %length) local_unnamed_addr #0 {
; CHECK-LABEL: test_ds
; CHECK-DAG: v_lshl_add_u64
; CHECK-DAG: v_add_f32_e32
; CHECK-NEXT: ASMSTART
entry:
  %a0 = tail call i32 @llvm.amdgcn.workgroup.id.x()
  %mul = shl i32 %a0, 6
  %a1 = tail call i32 @llvm.amdgcn.workitem.id.x()
  %add = add i32 %mul, %a1
  %cmp = icmp slt i32 %add, %length
  br i1 %cmp, label %if.then, label %if.end

if.then:                                          ; preds = %entry
  %idx.ext = sext i32 %add to i64
  %add.ptr = getelementptr inbounds float, ptr addrspace(1) %to.coerce, i64 %idx.ext
  %mul3 = shl nsw i32 %add, 2
  %idx.ext4 = sext i32 %mul3 to i64
  %add.ptr5 = getelementptr inbounds float, ptr addrspace(1) %from.coerce, i64 %idx.ext4
  %a2 = load <2 x float>, ptr addrspace(1) %add.ptr5, align 16
  %a20 = add i64 %idx.ext4, 2
  %a21 = getelementptr inbounds float, ptr addrspace(1) %from.coerce, i64 %a20
  %a22 = load <2 x float>, ptr addrspace(1) %a21, align 16
  %a3 = extractelement <2 x float> %a22, i64 1
  %a4 = extractelement <2 x float> %a2, i64 0
  %a5 = tail call contract noundef float asm "ds_read_b32 $0, $1 offset:0", "=v,v,~{memory}"(i32 ptrtoint (ptr addrspacecast (ptr addrspace(3) @_ZZ16group4_sum_floatPfPKfE6cpymem to ptr) to i32)) #4
  %a6 = extractelement <2 x float> %a2, i64 1
  %a7 = extractelement <2 x float> %a22, i64 0
  %add6 = fadd contract float %a6, %a7
  %add7 = fadd contract float %a5, %add6
  store float %add7, ptr addrspace(1) %add.ptr, align 4
  tail call void @llvm.amdgcn.sched.group.barrier(i32 2, i32 11, i32 0)
  tail call void @llvm.amdgcn.sched.group.barrier(i32 128, i32 1, i32 0)
  tail call void @llvm.amdgcn.sched.group.barrier(i32 2, i32 1, i32 0)
  br label %if.end

if.end:                                           ; preds = %if.then, %entry
  ret void
}

; The rounding mode def that strictfp adds to the asm is not an asm operand, so
; the asm still counts as VALU.
define void @test_strictfp(i32 inreg %k, ptr addrspace(1) %p, ptr addrspace(1) %q, float %x, float %y) #5 {
; CHECK-LABEL: test_strictfp:
; CHECK: ;;#ASMSTART
; CHECK-NEXT: v_add_f32_e32
; CHECK-NEXT: ;;#ASMEND
; CHECK-NEXT: s_mul_i32
  %a = call float asm "v_add_f32_e32 $0, $1, $2", "=v,v,v"(float %x, float %y)
  %m = mul i32 %k, 3
  store i32 %m, ptr addrspace(1) %q
  store float %a, ptr addrspace(1) %p
  call void @llvm.amdgcn.sched.group.barrier(i32 2, i32 1, i32 0)
  call void @llvm.amdgcn.sched.group.barrier(i32 4, i32 1, i32 0)
  ret void
}

; A physical register output is an implicit operand inside its group, and
; still counts.
define void @test_strictfp_physreg(i32 inreg %k, ptr addrspace(1) %p, ptr addrspace(1) %q) #5 {
; CHECK-LABEL: test_strictfp_physreg:
; CHECK: ;;#ASMSTART
; CHECK-NEXT: v_mov_b32_e32 v10, 1.0
; CHECK-NEXT: ;;#ASMEND
; CHECK-NEXT: s_mul_i32
  %a = call float asm "v_mov_b32_e32 v10, 1.0", "={v10}"()
  %m = mul i32 %k, 3
  store i32 %m, ptr addrspace(1) %q
  store float %a, ptr addrspace(1) %p
  call void @llvm.amdgcn.sched.group.barrier(i32 2, i32 1, i32 0)
  call void @llvm.amdgcn.sched.group.barrier(i32 4, i32 1, i32 0)
  ret void
}

; sched_barrier and iglp_opt classify the asm through the same code.
define void @test_strictfp_sched_barrier(ptr addrspace(1) %p, float %x, float %y) #5 {
; CHECK-LABEL: test_strictfp_sched_barrier:
; CHECK: v_add_f32_e32
  %a = call float asm "v_add_f32_e32 $0, $1, $2", "=v,v,v"(float %x, float %y)
  store float %a, ptr addrspace(1) %p
  call void @llvm.amdgcn.sched.barrier(i32 1)
  ret void
}

define void @test_strictfp_iglp_opt(ptr addrspace(1) %p, <4 x float> %c, float %x, float %y) #5 {
; CHECK-LABEL: test_strictfp_iglp_opt:
; CHECK: v_add_f32_e32
  %a = call float asm "v_add_f32_e32 $0, $1, $2", "=v,v,v"(float %x, float %y)
  %r = call <4 x float> @llvm.amdgcn.mfma.f32.4x4x1f32(float %a, float %y, <4 x float> %c, i32 0, i32 0, i32 0)
  store <4 x float> %r, ptr addrspace(1) %p
  call void @llvm.amdgcn.iglp.opt(i32 0)
  ret void
}

declare noundef i32 @llvm.amdgcn.workgroup.id.x() #1

declare noundef range(i32 0, 1024) i32 @llvm.amdgcn.workitem.id.x() #1

declare void @llvm.amdgcn.sched.group.barrier(i32 immarg, i32 immarg, i32 immarg) #2

attributes #0 = { convergent mustprogress norecurse nounwind "amdgpu-agpr-alloc"="1" "amdgpu-flat-work-group-size"="1,1024" "amdgpu-no-completion-action" "amdgpu-no-default-queue" "amdgpu-no-dispatch-id" "amdgpu-no-dispatch-ptr" "amdgpu-no-flat-scratch-init" "amdgpu-no-heap-ptr" "amdgpu-no-hostcall-ptr" "amdgpu-no-implicitarg-ptr" "amdgpu-no-lds-kernel-id" "amdgpu-no-multigrid-sync-arg" "amdgpu-no-queue-ptr" "amdgpu-no-workgroup-id-x" "amdgpu-no-workgroup-id-y" "amdgpu-no-workgroup-id-z" "amdgpu-no-workitem-id-x" "amdgpu-no-workitem-id-y" "amdgpu-no-workitem-id-z" "amdgpu-waves-per-eu"="4,8" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "uniform-work-group-size" }
attributes #1 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #2 = { convergent nocallback nofree nounwind willreturn }
attributes #3 = { convergent nounwind memory(none) }
attributes #4 = { convergent nounwind }
attributes #5 = { strictfp }
