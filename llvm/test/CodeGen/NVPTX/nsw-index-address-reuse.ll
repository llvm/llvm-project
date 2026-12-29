; RUN: llc < %s -mcpu=sm_80 | FileCheck %s
; RUN: %if ptxas-sm_80 %{ llc < %s -mcpu=sm_80 | %ptxas-verify -arch=sm_80 %}

; @no_nsw: default O3. Reassociate dropped nsw, so sext does not distribute
; over the adds and each address is sign-extended and scaled separately
; (one mul.wide.s32 per load in the loop).
;
; @nsw: O3 with -prefer-nowrap-over-reassociation. The adds keep nsw,
; so SeparateConstOffsetFromGEP/SLSR compute the second address as
; first + k * 4, with no multiply in the loop.
;
; For more information, see (llvm/test/Transforms/PhaseOrdering/prefer-nowrap-over-reassociation.ll)

target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @no_nsw(ptr addrspace(1) noalias nofree readonly captures(none) %a, ptr addrspace(1) noalias nofree writeonly captures(none) %out, i32 %row, i32 %k, i32 %lx, i32 %n) local_unnamed_addr {
; CHECK-LABEL: no_nsw(
; CHECK:       {
; CHECK-NEXT:    .reg .pred %p<2>;
; CHECK-NEXT:    .reg .b32 %r<11>;
; CHECK-NEXT:    .reg .b64 %rd<7>;
; CHECK-EMPTY:
; CHECK-NEXT:  // %bb.0: // %entry
; CHECK-NEXT:    ld.param.b32 %r9, [no_nsw_param_5];
; CHECK-NEXT:    ld.param.b32 %r1, [no_nsw_param_3];
; CHECK-NEXT:    ld.param.b64 %rd2, [no_nsw_param_1];
; CHECK-NEXT:    ld.param.b64 %rd1, [no_nsw_param_0];
; CHECK-NEXT:    ld.param.b32 %r2, [no_nsw_param_2];
; CHECK-NEXT:    ld.param.b32 %r3, [no_nsw_param_4];
; CHECK-NEXT:    add.s32 %r8, %r3, %r2;
; CHECK-NEXT:    mov.b32 %r10, 0f00000000;
; CHECK-NEXT:  $L__BB0_1: // %loop
; CHECK-NEXT:    // =>This Inner Loop Header: Depth=1
; CHECK-NEXT:    mul.wide.s32 %rd3, %r8, 4;
; CHECK-NEXT:    add.s64 %rd4, %rd1, %rd3;
; CHECK-NEXT:    ld.global.nc.b32 %r4, [%rd4];
; CHECK-NEXT:    add.s32 %r5, %r1, %r8;
; CHECK-NEXT:    mul.wide.s32 %rd5, %r5, 4;
; CHECK-NEXT:    add.s64 %rd6, %rd1, %rd5;
; CHECK-NEXT:    ld.global.nc.b32 %r6, [%rd6];
; CHECK-NEXT:    add.rn.f32 %r7, %r4, %r6;
; CHECK-NEXT:    add.rn.f32 %r10, %r10, %r7;
; CHECK-NEXT:    add.s32 %r9, %r9, -1;
; CHECK-NEXT:    add.s32 %r8, %r8, 16;
; CHECK-NEXT:    setp.ne.b32 %p1, %r9, 0;
; CHECK-NEXT:    @%p1 bra $L__BB0_1;
; CHECK-NEXT:  // %bb.2: // %exit
; CHECK-NEXT:    st.global.b32 [%rd2], %r10;
; CHECK-NEXT:    ret;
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
  %v0 = load float, ptr addrspace(1) %p0, align 4
  %i1 = add i32 %b1, %col
  %x1 = sext i32 %i1 to i64
  %p1 = getelementptr inbounds [4 x i8], ptr addrspace(1) %a, i64 %x1
  %v1 = load float, ptr addrspace(1) %p1, align 4
  %s = fadd float %v0, %v1
  %acc.next = fadd float %acc, %s
  %t.next = add nuw nsw i32 %t, 1
  %done = icmp eq i32 %t.next, %n
  br i1 %done, label %exit, label %loop

exit:                                             ; preds = %loop
  store float %acc.next, ptr addrspace(1) %out, align 4
  ret void
}

define ptx_kernel void @nsw(ptr addrspace(1) noalias nofree readonly captures(none) %a, ptr addrspace(1) noalias nofree writeonly captures(none) %out, i32 %row, i32 %k, i32 %lx, i32 %n) local_unnamed_addr {
; CHECK-LABEL: nsw(
; CHECK:       {
; CHECK-NEXT:    .reg .pred %p<2>;
; CHECK-NEXT:    .reg .b32 %r<7>;
; CHECK-NEXT:    .reg .b64 %rd<10>;
; CHECK-EMPTY:
; CHECK-NEXT:  // %bb.0: // %entry
; CHECK-NEXT:    ld.param.b32 %r5, [nsw_param_5];
; CHECK-NEXT:    ld.param.b32 %r1, [nsw_param_3];
; CHECK-NEXT:    ld.param.b64 %rd1, [nsw_param_1];
; CHECK-NEXT:    ld.param.b64 %rd2, [nsw_param_0];
; CHECK-NEXT:    ld.param.s32 %rd3, [nsw_param_2];
; CHECK-NEXT:    ld.param.s32 %rd4, [nsw_param_4];
; CHECK-NEXT:    add.s64 %rd5, %rd4, %rd3;
; CHECK-NEXT:    shl.b64 %rd6, %rd5, 2;
; CHECK-NEXT:    add.s64 %rd9, %rd2, %rd6;
; CHECK-NEXT:    mov.b32 %r6, 0f00000000;
; CHECK-NEXT:    mul.wide.s32 %rd7, %r1, 4;
; CHECK-NEXT:  $L__BB1_1: // %loop
; CHECK-NEXT:    // =>This Inner Loop Header: Depth=1
; CHECK-NEXT:    ld.global.nc.b32 %r2, [%rd9];
; CHECK-NEXT:    add.s64 %rd8, %rd9, %rd7;
; CHECK-NEXT:    ld.global.nc.b32 %r3, [%rd8];
; CHECK-NEXT:    add.rn.f32 %r4, %r2, %r3;
; CHECK-NEXT:    add.rn.f32 %r6, %r6, %r4;
; CHECK-NEXT:    add.s32 %r5, %r5, -1;
; CHECK-NEXT:    add.s64 %rd9, %rd9, 64;
; CHECK-NEXT:    setp.ne.b32 %p1, %r5, 0;
; CHECK-NEXT:    @%p1 bra $L__BB1_1;
; CHECK-NEXT:  // %bb.2: // %exit
; CHECK-NEXT:    st.global.b32 [%rd1], %r6;
; CHECK-NEXT:    ret;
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
  %v0 = load float, ptr addrspace(1) %p0, align 4
  %b1 = add nsw i32 %row1, %col
  %i1 = add nsw i32 %lx, %b1
  %x1 = sext i32 %i1 to i64
  %p1 = getelementptr inbounds [4 x i8], ptr addrspace(1) %a, i64 %x1
  %v1 = load float, ptr addrspace(1) %p1, align 4
  %s = fadd float %v0, %v1
  %acc.next = fadd float %acc, %s
  %t.next = add nuw nsw i32 %t, 1
  %done = icmp eq i32 %t.next, %n
  br i1 %done, label %exit, label %loop

exit:                                             ; preds = %loop
  store float %acc.next, ptr addrspace(1) %out, align 4
  ret void
}
