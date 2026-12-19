; RUN: llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1100 < %s | FileCheck %s

; @no_nsw: default O3. Reassociate dropped nsw, so sext does not distribute
; over the adds and each address is sign-extended and scaled separately
; (one mul.wide.s32 per load in the loop).
;
; @nsw: O3 with -prefer-nowrap-over-reassociation. The adds keep nsw,
; so SeparateConstOffsetFromGEP/SLSR compute the second address as
; first + k * 4, with no multiply in the loop.
;
; For more information, see (llvm/test/Transforms/PhaseOrdering/prefer-nowrap-over-reassociation.ll)

define amdgpu_kernel void @no_nsw(ptr addrspace(1) noalias nofree readonly captures(none) %a, ptr addrspace(1) noalias nofree writeonly captures(none) %out, i32 %row, i32 %k, i32 %lx, i32 %n) local_unnamed_addr {
; CHECK-LABEL: no_nsw:
; CHECK:       ; %bb.0: ; %entry
; CHECK-NEXT:    s_load_b256 s[0:7], s[4:5], 0x0
; CHECK-NEXT:    v_mov_b32_e32 v0, 0
; CHECK-NEXT:    s_waitcnt lgkmcnt(0)
; CHECK-NEXT:    s_add_i32 s8, s6, s4
; CHECK-NEXT:    .p2align 6
; CHECK-NEXT:  .LBB0_1: ; %loop
; CHECK-NEXT:    ; =>This Inner Loop Header: Depth=1
; CHECK-NEXT:    s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
; CHECK-NEXT:    s_ashr_i32 s9, s8, 31
; CHECK-NEXT:    s_lshl_b64 s[10:11], s[8:9], 2
; CHECK-NEXT:    s_delay_alu instid0(SALU_CYCLE_1) | instskip(SKIP_2) | instid1(SALU_CYCLE_1)
; CHECK-NEXT:    s_add_u32 s10, s0, s10
; CHECK-NEXT:    s_addc_u32 s11, s1, s11
; CHECK-NEXT:    s_add_i32 s12, s5, s8
; CHECK-NEXT:    s_ashr_i32 s13, s12, 31
; CHECK-NEXT:    s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
; CHECK-NEXT:    s_lshl_b64 s[12:13], s[12:13], 2
; CHECK-NEXT:    s_add_u32 s12, s0, s12
; CHECK-NEXT:    s_addc_u32 s13, s1, s13
; CHECK-NEXT:    s_clause 0x1
; CHECK-NEXT:    s_load_b32 s4, s[10:11], 0x0
; CHECK-NEXT:    s_load_b32 s6, s[12:13], 0x0
; CHECK-NEXT:    s_add_i32 s7, s7, -1
; CHECK-NEXT:    s_add_i32 s8, s8, 16
; CHECK-NEXT:    s_cmp_lg_u32 s7, 0
; CHECK-NEXT:    s_waitcnt lgkmcnt(0)
; CHECK-NEXT:    v_add_f32_e64 v1, s4, s6
; CHECK-NEXT:    s_delay_alu instid0(VALU_DEP_1)
; CHECK-NEXT:    v_add_f32_e32 v0, v0, v1
; CHECK-NEXT:    s_cbranch_scc1 .LBB0_1
; CHECK-NEXT:  ; %bb.2: ; %exit
; CHECK-NEXT:    v_mov_b32_e32 v1, 0
; CHECK-NEXT:    global_store_b32 v1, v0, s[2:3]
; CHECK-NEXT:    s_endpgm
entry:
  %b0 = add i32 %lx, %row
  %b1 = add i32 %b0, %k
  br label %loop

loop:                                             ; preds = %loop, %entry
  %t = phi i32 [ 0, %entry ], [ %t.next, %loop ]
  %acc = phi float [ 0.000000e+00, %entry ], [ %acc.next, %loop ]
  %col = shl nuw nsw i32 %t, 4
  %i0 = add i32 %b0, %col
  %x0 = sext i32 %i0 to i64
  %p0 = getelementptr inbounds [4 x i8], ptr addrspace(1) %a, i64 %x0
  %v0 = load float, ptr addrspace(1) %p0, align 4, !amdgpu.noclobber !0
  %i1 = add i32 %b1, %col
  %x1 = sext i32 %i1 to i64
  %p1 = getelementptr inbounds [4 x i8], ptr addrspace(1) %a, i64 %x1
  %v1 = load float, ptr addrspace(1) %p1, align 4, !amdgpu.noclobber !0
  %s = fadd float %v0, %v1
  %acc.next = fadd float %acc, %s
  %t.next = add nuw nsw i32 %t, 1
  %done = icmp eq i32 %t.next, %n
  br i1 %done, label %exit, label %loop

exit:                                             ; preds = %loop
  store float %acc.next, ptr addrspace(1) %out, align 4
  ret void
}

define amdgpu_kernel void @nsw(ptr addrspace(1) noalias nofree readonly captures(none) %a, ptr addrspace(1) noalias nofree writeonly captures(none) %out, i32 %row, i32 %k, i32 %lx, i32 %n) local_unnamed_addr {
; CHECK-LABEL: nsw:
; CHECK:       ; %bb.0: ; %entry
; CHECK-NEXT:    s_load_b256 s[0:7], s[4:5], 0x0
; CHECK-NEXT:    v_mov_b32_e32 v0, 0
; CHECK-NEXT:    s_waitcnt lgkmcnt(0)
; CHECK-NEXT:    s_ashr_i32 s9, s5, 31
; CHECK-NEXT:    s_mov_b32 s8, s5
; CHECK-NEXT:    s_add_i32 s4, s4, s6
; CHECK-NEXT:    s_lshl_b64 s[8:9], s[8:9], 2
; CHECK-NEXT:    .p2align 6
; CHECK-NEXT:  .LBB1_1: ; %loop
; CHECK-NEXT:    ; =>This Inner Loop Header: Depth=1
; CHECK-NEXT:    s_ashr_i32 s5, s4, 31
; CHECK-NEXT:    s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)
; CHECK-NEXT:    s_lshl_b64 s[10:11], s[4:5], 2
; CHECK-NEXT:    s_add_u32 s10, s0, s10
; CHECK-NEXT:    s_addc_u32 s11, s1, s11
; CHECK-NEXT:    s_add_u32 s12, s10, s8
; CHECK-NEXT:    s_addc_u32 s13, s11, s9
; CHECK-NEXT:    s_clause 0x1
; CHECK-NEXT:    s_load_b32 s5, s[10:11], 0x0
; CHECK-NEXT:    s_load_b32 s6, s[12:13], 0x0
; CHECK-NEXT:    s_add_i32 s7, s7, -1
; CHECK-NEXT:    s_add_i32 s4, s4, 16
; CHECK-NEXT:    s_cmp_lg_u32 s7, 0
; CHECK-NEXT:    s_waitcnt lgkmcnt(0)
; CHECK-NEXT:    v_add_f32_e64 v1, s5, s6
; CHECK-NEXT:    s_delay_alu instid0(VALU_DEP_1)
; CHECK-NEXT:    v_add_f32_e32 v0, v0, v1
; CHECK-NEXT:    s_cbranch_scc1 .LBB1_1
; CHECK-NEXT:  ; %bb.2: ; %exit
; CHECK-NEXT:    v_mov_b32_e32 v1, 0
; CHECK-NEXT:    global_store_b32 v1, v0, s[2:3]
; CHECK-NEXT:    s_endpgm
entry:
  %row1 = add nsw i32 %row, %k
  br label %loop

loop:                                             ; preds = %loop, %entry
  %t = phi i32 [ 0, %entry ], [ %t.next, %loop ]
  %acc = phi float [ 0.000000e+00, %entry ], [ %acc.next, %loop ]
  %col = shl nuw nsw i32 %t, 4
  %b0 = add nsw i32 %row, %col
  %i0 = add nsw i32 %lx, %b0
  %x0 = sext i32 %i0 to i64
  %p0 = getelementptr inbounds [4 x i8], ptr addrspace(1) %a, i64 %x0
  %v0 = load float, ptr addrspace(1) %p0, align 4, !amdgpu.noclobber !0
  %b1 = add nsw i32 %row1, %col
  %i1 = add nsw i32 %lx, %b1
  %x1 = sext i32 %i1 to i64
  %p1 = getelementptr inbounds [4 x i8], ptr addrspace(1) %a, i64 %x1
  %v1 = load float, ptr addrspace(1) %p1, align 4, !amdgpu.noclobber !0
  %s = fadd float %v0, %v1
  %acc.next = fadd float %acc, %s
  %t.next = add nuw nsw i32 %t, 1
  %done = icmp eq i32 %t.next, %n
  br i1 %done, label %exit, label %loop

exit:                                             ; preds = %loop
  store float %acc.next, ptr addrspace(1) %out, align 4
  ret void
}

!0 = !{}
