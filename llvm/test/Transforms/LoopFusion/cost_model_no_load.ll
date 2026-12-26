; RUN: opt -passes=loop-simplify,loop-fusion -disable-output -pass-remarks=loop-fusion -pass-remarks-missed=loop-fusion < %s 2>&1 | FileCheck %s

; Single read-free bridge fuses across to the reusing loop.
; CHECK: [no_load_between_reusing_loops]{{.*}}Loops fused
; CHECK: [no_load_between_reusing_loops]{{.*}}Loops fused

; Two consecutive read-free bridges also fuse.
; CHECK: [two_no_load_between_reusing_loops]{{.*}}Loops fused
; CHECK: [two_no_load_between_reusing_loops]{{.*}}Loops fused
; CHECK: [two_no_load_between_reusing_loops]{{.*}}Loops fused

; No fusion when the downstream loop has no reuse with FC0.
; CHECK: [no_load_before_unrelated_loop]{{.*}}found 0 cross-loop reused values
; CHECK: [no_load_before_unrelated_loop]{{.*}}found 0 cross-loop reused values

; No fusion when the downstream loop has a different trip count.
; CHECK: [no_load_before_different_trip_count]{{.*}}found 0 cross-loop reused values
; CHECK: [no_load_before_different_trip_count]{{.*}}Loop trip counts are not the same

; Bridge overwriting the only reused array skips FC0; bridge fuses with FC2.
; CHECK: [no_load_overwrites_reused_array]{{.*}}found 0 cross-loop reused values
; CHECK: [no_load_overwrites_reused_array]{{.*}}Loops fused

; No fusion when a backward dependence blocks FC1+FC2.
; CHECK: [no_load_before_illegal_dep]{{.*}}found 0 cross-loop reused values
; CHECK: [no_load_before_illegal_dep]{{.*}}Dependencies prevent fusion

; Middle loop with loads does not trigger lookahead.
; CHECK: [middle_loop_with_load]{{.*}}found 0 cross-loop reused values
; CHECK: [middle_loop_with_load]{{.*}}found 0 cross-loop reused values

; Preheader load in FC2 conflicting with FC0 store blocks lookahead.
; CHECK: [no_load_before_fc0_preheader_conflict]{{.*}}found 0 cross-loop reused values
; CHECK: [no_load_before_fc0_preheader_conflict]{{.*}}found 0 cross-loop reused values

; Veto when pulling FC0 into FC2 would break FC2+FC3 fusion via dependence.
; CHECK: [no_load_would_break_downstream_fusion]{{.*}}found 0 cross-loop reused values
; CHECK: [no_load_would_break_downstream_fusion]{{.*}}found 0 cross-loop reused values
; CHECK: [no_load_would_break_downstream_fusion]{{.*}}Loops fused

; Read-free loop with a call is not a bridge.
; CHECK: [no_load_with_call]{{.*}}found 0 cross-loop reused values
; CHECK: [no_load_with_call]{{.*}}found 0 cross-loop reused values

; Innermost read-free loop with internal control flow is not a bridge.
; CHECK: [no_load_with_branch]{{.*}}found 0 cross-loop reused values
; CHECK: [no_load_with_branch]{{.*}}found 0 cross-loop reused values

; Surviving RAR reuse still triggers lookahead when RAW reuse is overwritten.
; CHECK: [no_load_kills_raw_keeps_rar]{{.*}}Loops fused
; CHECK: [no_load_kills_raw_keeps_rar]{{.*}}Loops fused

; Veto when pulling FC0 into FC2 would break FC2+FC3 preheader hoisting.
; CHECK: [no_load_would_break_downstream_preheader_fusion]{{.*}}found 0 cross-loop reused values
; CHECK: [no_load_would_break_downstream_preheader_fusion]{{.*}}found 0 cross-loop reused values
; CHECK: [no_load_would_break_downstream_preheader_fusion]{{.*}}Loops fused

declare i32 @pure_fn(i64) memory(none) willreturn nounwind

define void @no_load_between_reusing_loops(ptr noalias %a, ptr noalias %b,
                                           ptr noalias %c, ptr noalias %d,
                                           i32 %x, i64 %n) {
entry:
  br label %l1
l1:
  %i1 = phi i64 [ 0, %entry ], [ %i1.n, %l1 ]
  %p.b1 = getelementptr inbounds i32, ptr %b, i64 %i1
  %v1 = load i32, ptr %p.b1
  %p.a1 = getelementptr inbounds i32, ptr %a, i64 %i1
  store i32 %v1, ptr %p.a1
  %i1.n = add nuw nsw i64 %i1, 1
  %c1 = icmp ult i64 %i1.n, %n
  br i1 %c1, label %l1, label %l2
l2:
  %i2 = phi i64 [ 0, %l1 ], [ %i2.n, %l2 ]
  %p.c = getelementptr inbounds i32, ptr %c, i64 %i2
  store i32 %x, ptr %p.c
  %i2.n = add nuw nsw i64 %i2, 1
  %c2 = icmp ult i64 %i2.n, %n
  br i1 %c2, label %l2, label %l3
l3:
  %i3 = phi i64 [ 0, %l2 ], [ %i3.n, %l3 ]
  %p.a3 = getelementptr inbounds i32, ptr %a, i64 %i3
  %v3 = load i32, ptr %p.a3
  %p.d = getelementptr inbounds i32, ptr %d, i64 %i3
  store i32 %v3, ptr %p.d
  %i3.n = add nuw nsw i64 %i3, 1
  %c3 = icmp ult i64 %i3.n, %n
  br i1 %c3, label %l3, label %exit
exit:
  ret void
}

define void @two_no_load_between_reusing_loops(ptr noalias %a, ptr noalias %b,
                                               ptr noalias %c, ptr noalias %d,
                                               ptr noalias %e, i32 %x, i32 %y,
                                               i64 %n) {
entry:
  br label %l1
l1:
  %i1 = phi i64 [ 0, %entry ], [ %i1.n, %l1 ]
  %p.b1 = getelementptr inbounds i32, ptr %b, i64 %i1
  %v1 = load i32, ptr %p.b1
  %p.a1 = getelementptr inbounds i32, ptr %a, i64 %i1
  store i32 %v1, ptr %p.a1
  %i1.n = add nuw nsw i64 %i1, 1
  %c1 = icmp ult i64 %i1.n, %n
  br i1 %c1, label %l1, label %l2
l2:
  %i2 = phi i64 [ 0, %l1 ], [ %i2.n, %l2 ]
  %p.c = getelementptr inbounds i32, ptr %c, i64 %i2
  store i32 %x, ptr %p.c
  %i2.n = add nuw nsw i64 %i2, 1
  %c2 = icmp ult i64 %i2.n, %n
  br i1 %c2, label %l2, label %l3
l3:
  %i3 = phi i64 [ 0, %l2 ], [ %i3.n, %l3 ]
  %p.e = getelementptr inbounds i32, ptr %e, i64 %i3
  store i32 %y, ptr %p.e
  %i3.n = add nuw nsw i64 %i3, 1
  %c3 = icmp ult i64 %i3.n, %n
  br i1 %c3, label %l3, label %l4
l4:
  %i4 = phi i64 [ 0, %l3 ], [ %i4.n, %l4 ]
  %p.a4 = getelementptr inbounds i32, ptr %a, i64 %i4
  %v4 = load i32, ptr %p.a4
  %p.d = getelementptr inbounds i32, ptr %d, i64 %i4
  store i32 %v4, ptr %p.d
  %i4.n = add nuw nsw i64 %i4, 1
  %c4 = icmp ult i64 %i4.n, %n
  br i1 %c4, label %l4, label %exit
exit:
  ret void
}

define void @no_load_before_unrelated_loop(ptr noalias %a, ptr noalias %b,
                                           ptr noalias %c, ptr noalias %d,
                                           ptr noalias %e, i32 %x, i64 %n) {
entry:
  br label %l1
l1:
  %i1 = phi i64 [ 0, %entry ], [ %i1.n, %l1 ]
  %p.b1 = getelementptr inbounds i32, ptr %b, i64 %i1
  %v1 = load i32, ptr %p.b1
  %p.a1 = getelementptr inbounds i32, ptr %a, i64 %i1
  store i32 %v1, ptr %p.a1
  %i1.n = add nuw nsw i64 %i1, 1
  %c1 = icmp ult i64 %i1.n, %n
  br i1 %c1, label %l1, label %l2
l2:
  %i2 = phi i64 [ 0, %l1 ], [ %i2.n, %l2 ]
  %p.c = getelementptr inbounds i32, ptr %c, i64 %i2
  store i32 %x, ptr %p.c
  %i2.n = add nuw nsw i64 %i2, 1
  %c2 = icmp ult i64 %i2.n, %n
  br i1 %c2, label %l2, label %l3
l3:
  %i3 = phi i64 [ 0, %l2 ], [ %i3.n, %l3 ]
  %p.e = getelementptr inbounds i32, ptr %e, i64 %i3
  %v3 = load i32, ptr %p.e
  %p.d = getelementptr inbounds i32, ptr %d, i64 %i3
  store i32 %v3, ptr %p.d
  %i3.n = add nuw nsw i64 %i3, 1
  %c3 = icmp ult i64 %i3.n, %n
  br i1 %c3, label %l3, label %exit
exit:
  ret void
}

define void @no_load_before_different_trip_count(ptr noalias %a, ptr noalias %b,
                                                 ptr noalias %c, ptr noalias %d,
                                                 i32 %x, i64 %n, i64 %m) {
entry:
  br label %l1
l1:
  %i1 = phi i64 [ 0, %entry ], [ %i1.n, %l1 ]
  %p.b1 = getelementptr inbounds i32, ptr %b, i64 %i1
  %v1 = load i32, ptr %p.b1
  %p.a1 = getelementptr inbounds i32, ptr %a, i64 %i1
  store i32 %v1, ptr %p.a1
  %i1.n = add nuw nsw i64 %i1, 1
  %c1 = icmp ult i64 %i1.n, %n
  br i1 %c1, label %l1, label %l2
l2:
  %i2 = phi i64 [ 0, %l1 ], [ %i2.n, %l2 ]
  %p.c = getelementptr inbounds i32, ptr %c, i64 %i2
  store i32 %x, ptr %p.c
  %i2.n = add nuw nsw i64 %i2, 1
  %c2 = icmp ult i64 %i2.n, %n
  br i1 %c2, label %l2, label %l3
l3:
  %i3 = phi i64 [ 0, %l2 ], [ %i3.n, %l3 ]
  %p.a3 = getelementptr inbounds i32, ptr %a, i64 %i3
  %v3 = load i32, ptr %p.a3
  %p.d = getelementptr inbounds i32, ptr %d, i64 %i3
  store i32 %v3, ptr %p.d
  %i3.n = add nuw nsw i64 %i3, 1
  %c3 = icmp ult i64 %i3.n, %m
  br i1 %c3, label %l3, label %exit
exit:
  ret void
}

define void @no_load_overwrites_reused_array(ptr noalias %a, ptr noalias %b,
                                             ptr noalias %d, i32 %x, i64 %n) {
entry:
  br label %l1
l1:
  %i1 = phi i64 [ 0, %entry ], [ %i1.n, %l1 ]
  %p.b1 = getelementptr inbounds i32, ptr %b, i64 %i1
  %v1 = load i32, ptr %p.b1
  %p.a1 = getelementptr inbounds i32, ptr %a, i64 %i1
  store i32 %v1, ptr %p.a1
  %i1.n = add nuw nsw i64 %i1, 1
  %c1 = icmp ult i64 %i1.n, %n
  br i1 %c1, label %l1, label %l2
l2:
  %i2 = phi i64 [ 0, %l1 ], [ %i2.n, %l2 ]
  %p.a2 = getelementptr inbounds i32, ptr %a, i64 %i2
  store i32 %x, ptr %p.a2
  %i2.n = add nuw nsw i64 %i2, 1
  %c2 = icmp ult i64 %i2.n, %n
  br i1 %c2, label %l2, label %l3
l3:
  %i3 = phi i64 [ 0, %l2 ], [ %i3.n, %l3 ]
  %p.a3 = getelementptr inbounds i32, ptr %a, i64 %i3
  %v3 = load i32, ptr %p.a3
  %p.d = getelementptr inbounds i32, ptr %d, i64 %i3
  store i32 %v3, ptr %p.d
  %i3.n = add nuw nsw i64 %i3, 1
  %c3 = icmp ult i64 %i3.n, %n
  br i1 %c3, label %l3, label %exit
exit:
  ret void
}

define void @no_load_before_illegal_dep(ptr noalias %a, ptr noalias %b,
                                        ptr noalias %c, ptr noalias %d,
                                        i32 %x, i64 %n) {
entry:
  br label %l1
l1:
  %i1 = phi i64 [ 0, %entry ], [ %i1.n, %l1 ]
  %p.b1 = getelementptr inbounds i32, ptr %b, i64 %i1
  %v1 = load i32, ptr %p.b1
  %p.a1 = getelementptr inbounds i32, ptr %a, i64 %i1
  store i32 %v1, ptr %p.a1
  %i1.n = add nuw nsw i64 %i1, 1
  %c1 = icmp ult i64 %i1.n, %n
  br i1 %c1, label %l1, label %l2
l2:
  %i2 = phi i64 [ 0, %l1 ], [ %i2.n, %l2 ]
  %p.c2 = getelementptr inbounds i32, ptr %c, i64 %i2
  store i32 %x, ptr %p.c2
  %i2.n = add nuw nsw i64 %i2, 1
  %c2 = icmp ult i64 %i2.n, %n
  br i1 %c2, label %l2, label %l3
l3:
  %i3 = phi i64 [ 0, %l2 ], [ %i3.n, %l3 ]
  %p.a3 = getelementptr inbounds i32, ptr %a, i64 %i3
  %va = load i32, ptr %p.a3
  %i3.p1 = add nuw nsw i64 %i3, 1
  %p.c3 = getelementptr inbounds i32, ptr %c, i64 %i3.p1
  %vc = load i32, ptr %p.c3
  %sum = add i32 %va, %vc
  %p.d = getelementptr inbounds i32, ptr %d, i64 %i3
  store i32 %sum, ptr %p.d
  %i3.n = add nuw nsw i64 %i3, 1
  %c3 = icmp ult i64 %i3.n, %n
  br i1 %c3, label %l3, label %exit
exit:
  ret void
}

define void @middle_loop_with_load(ptr noalias %a, ptr noalias %b,
                                   ptr noalias %c, ptr noalias %d,
                                   ptr noalias %e, i64 %n) {
entry:
  br label %l1
l1:
  %i1 = phi i64 [ 0, %entry ], [ %i1.n, %l1 ]
  %p.b1 = getelementptr inbounds i32, ptr %b, i64 %i1
  %v1 = load i32, ptr %p.b1
  %p.a1 = getelementptr inbounds i32, ptr %a, i64 %i1
  store i32 %v1, ptr %p.a1
  %i1.n = add nuw nsw i64 %i1, 1
  %c1 = icmp ult i64 %i1.n, %n
  br i1 %c1, label %l1, label %l2
l2:
  %i2 = phi i64 [ 0, %l1 ], [ %i2.n, %l2 ]
  %p.e = getelementptr inbounds i32, ptr %e, i64 %i2
  %v2 = load i32, ptr %p.e
  %p.c = getelementptr inbounds i32, ptr %c, i64 %i2
  store i32 %v2, ptr %p.c
  %i2.n = add nuw nsw i64 %i2, 1
  %c2 = icmp ult i64 %i2.n, %n
  br i1 %c2, label %l2, label %l3
l3:
  %i3 = phi i64 [ 0, %l2 ], [ %i3.n, %l3 ]
  %p.a3 = getelementptr inbounds i32, ptr %a, i64 %i3
  %v3 = load i32, ptr %p.a3
  %p.d = getelementptr inbounds i32, ptr %d, i64 %i3
  store i32 %v3, ptr %p.d
  %i3.n = add nuw nsw i64 %i3, 1
  %c3 = icmp ult i64 %i3.n, %n
  br i1 %c3, label %l3, label %exit
exit:
  ret void
}

define void @no_load_before_fc0_preheader_conflict(ptr noalias %a,
                                                   ptr noalias %b,
                                                   ptr noalias %c,
                                                   ptr noalias %d, i32 %x,
                                                   i64 %n) {
entry:
  br label %l1
l1:
  %i1 = phi i64 [ 0, %entry ], [ %i1.n, %l1 ]
  %p.b1 = getelementptr inbounds i32, ptr %b, i64 %i1
  %v1 = load i32, ptr %p.b1
  %p.a1 = getelementptr inbounds i32, ptr %a, i64 %i1
  store i32 %v1, ptr %p.a1
  %i1.n = add nuw nsw i64 %i1, 1
  %c1 = icmp ult i64 %i1.n, %n
  br i1 %c1, label %l1, label %l2
l2:
  %i2 = phi i64 [ 0, %l1 ], [ %i2.n, %l2 ]
  %p.c = getelementptr inbounds i32, ptr %c, i64 %i2
  store i32 %x, ptr %p.c
  %i2.n = add nuw nsw i64 %i2, 1
  %c2 = icmp ult i64 %i2.n, %n
  br i1 %c2, label %l2, label %l3.ph
l3.ph:
  %a0 = load i32, ptr %a
  br label %l3
l3:
  %i3 = phi i64 [ 0, %l3.ph ], [ %i3.n, %l3 ]
  %p.b3 = getelementptr inbounds i32, ptr %b, i64 %i3
  %v3 = load i32, ptr %p.b3
  %sum = add i32 %v3, %a0
  %p.d = getelementptr inbounds i32, ptr %d, i64 %i3
  store i32 %sum, ptr %p.d
  %i3.n = add nuw nsw i64 %i3, 1
  %c3 = icmp ult i64 %i3.n, %n
  br i1 %c3, label %l3, label %exit
exit:
  ret void
}

define void @no_load_would_break_downstream_fusion(ptr noalias %a,
                                                   ptr noalias %b,
                                                   ptr noalias %c,
                                                   ptr noalias %d,
                                                   ptr noalias %e, i32 %x,
                                                   i64 %n) {
entry:
  br label %l1
l1:
  %i1 = phi i64 [ 0, %entry ], [ %i1.n, %l1 ]
  %p.b1 = getelementptr inbounds i32, ptr %b, i64 %i1
  %v1 = load i32, ptr %p.b1
  %p.a1 = getelementptr inbounds i32, ptr %a, i64 %i1
  store i32 %v1, ptr %p.a1
  %i1.n = add nuw nsw i64 %i1, 1
  %c1 = icmp ult i64 %i1.n, %n
  br i1 %c1, label %l1, label %l2
l2:
  %i2 = phi i64 [ 0, %l1 ], [ %i2.n, %l2 ]
  %p.c = getelementptr inbounds i32, ptr %c, i64 %i2
  store i32 %x, ptr %p.c
  %i2.n = add nuw nsw i64 %i2, 1
  %c2 = icmp ult i64 %i2.n, %n
  br i1 %c2, label %l2, label %l3
l3:
  %i3 = phi i64 [ 0, %l2 ], [ %i3.n, %l3 ]
  %p.b3 = getelementptr inbounds i32, ptr %b, i64 %i3
  %v3 = load i32, ptr %p.b3
  %p.d3 = getelementptr inbounds i32, ptr %d, i64 %i3
  store i32 %v3, ptr %p.d3
  %i3.n = add nuw nsw i64 %i3, 1
  %c3 = icmp ult i64 %i3.n, %n
  br i1 %c3, label %l3, label %l4
l4:
  %i4 = phi i64 [ 0, %l3 ], [ %i4.n, %l4 ]
  %p.d4 = getelementptr inbounds i32, ptr %d, i64 %i4
  %vd = load i32, ptr %p.d4
  %i4.p1 = add nuw nsw i64 %i4, 1
  %p.a4 = getelementptr inbounds i32, ptr %a, i64 %i4.p1
  %va = load i32, ptr %p.a4
  %sum = add i32 %vd, %va
  %p.e = getelementptr inbounds i32, ptr %e, i64 %i4
  store i32 %sum, ptr %p.e
  %i4.n = add nuw nsw i64 %i4, 1
  %c4 = icmp ult i64 %i4.n, %n
  br i1 %c4, label %l4, label %exit
exit:
  ret void
}

define void @no_load_with_call(ptr noalias %a, ptr noalias %b, ptr noalias %c,
                               ptr noalias %d, i64 %n) {
entry:
  br label %l1
l1:
  %i1 = phi i64 [ 0, %entry ], [ %i1.n, %l1 ]
  %p.b1 = getelementptr inbounds i32, ptr %b, i64 %i1
  %v1 = load i32, ptr %p.b1
  %p.a1 = getelementptr inbounds i32, ptr %a, i64 %i1
  store i32 %v1, ptr %p.a1
  %i1.n = add nuw nsw i64 %i1, 1
  %c1 = icmp ult i64 %i1.n, %n
  br i1 %c1, label %l1, label %l2
l2:
  %i2 = phi i64 [ 0, %l1 ], [ %i2.n, %l2 ]
  %v2 = call i32 @pure_fn(i64 %i2)
  %p.c = getelementptr inbounds i32, ptr %c, i64 %i2
  store i32 %v2, ptr %p.c
  %i2.n = add nuw nsw i64 %i2, 1
  %c2 = icmp ult i64 %i2.n, %n
  br i1 %c2, label %l2, label %l3
l3:
  %i3 = phi i64 [ 0, %l2 ], [ %i3.n, %l3 ]
  %p.a3 = getelementptr inbounds i32, ptr %a, i64 %i3
  %v3 = load i32, ptr %p.a3
  %p.d = getelementptr inbounds i32, ptr %d, i64 %i3
  store i32 %v3, ptr %p.d
  %i3.n = add nuw nsw i64 %i3, 1
  %c3 = icmp ult i64 %i3.n, %n
  br i1 %c3, label %l3, label %exit
exit:
  ret void
}

define void @no_load_with_branch(ptr noalias %a, ptr noalias %b, ptr noalias %c,
                                 ptr noalias %d, i32 %x, i64 %n) {
entry:
  br label %l1
l1:
  %i1 = phi i64 [ 0, %entry ], [ %i1.n, %l1 ]
  %p.b1 = getelementptr inbounds i32, ptr %b, i64 %i1
  %v1 = load i32, ptr %p.b1
  %p.a1 = getelementptr inbounds i32, ptr %a, i64 %i1
  store i32 %v1, ptr %p.a1
  %i1.n = add nuw nsw i64 %i1, 1
  %c1 = icmp ult i64 %i1.n, %n
  br i1 %c1, label %l1, label %l2
l2:
  %i2 = phi i64 [ 0, %l1 ], [ %i2.n, %l2.latch ]
  %even = trunc i64 %i2 to i1
  br i1 %even, label %l2.store, label %l2.latch
l2.store:
  %p.c = getelementptr inbounds i32, ptr %c, i64 %i2
  store i32 %x, ptr %p.c
  br label %l2.latch
l2.latch:
  %i2.n = add nuw nsw i64 %i2, 1
  %c2 = icmp ult i64 %i2.n, %n
  br i1 %c2, label %l2, label %l3
l3:
  %i3 = phi i64 [ 0, %l2.latch ], [ %i3.n, %l3 ]
  %p.a3 = getelementptr inbounds i32, ptr %a, i64 %i3
  %v3 = load i32, ptr %p.a3
  %p.d = getelementptr inbounds i32, ptr %d, i64 %i3
  store i32 %v3, ptr %p.d
  %i3.n = add nuw nsw i64 %i3, 1
  %c3 = icmp ult i64 %i3.n, %n
  br i1 %c3, label %l3, label %exit
exit:
  ret void
}

define void @no_load_kills_raw_keeps_rar(ptr noalias %a, ptr noalias %b,
                                         ptr noalias %d, i32 %x, i64 %n) {
entry:
  br label %l1
l1:
  %i1 = phi i64 [ 0, %entry ], [ %i1.n, %l1 ]
  %p.b1 = getelementptr inbounds i32, ptr %b, i64 %i1
  %v1 = load i32, ptr %p.b1
  %p.a1 = getelementptr inbounds i32, ptr %a, i64 %i1
  store i32 %v1, ptr %p.a1
  %i1.n = add nuw nsw i64 %i1, 1
  %c1 = icmp ult i64 %i1.n, %n
  br i1 %c1, label %l1, label %l2
l2:
  %i2 = phi i64 [ 0, %l1 ], [ %i2.n, %l2 ]
  %p.a2 = getelementptr inbounds i32, ptr %a, i64 %i2
  store i32 %x, ptr %p.a2
  %i2.n = add nuw nsw i64 %i2, 1
  %c2 = icmp ult i64 %i2.n, %n
  br i1 %c2, label %l2, label %l3
l3:
  %i3 = phi i64 [ 0, %l2 ], [ %i3.n, %l3 ]
  %p.a3 = getelementptr inbounds i32, ptr %a, i64 %i3
  %va = load i32, ptr %p.a3
  %p.b3 = getelementptr inbounds i32, ptr %b, i64 %i3
  %vb = load i32, ptr %p.b3
  %sum = add i32 %va, %vb
  %p.d = getelementptr inbounds i32, ptr %d, i64 %i3
  store i32 %sum, ptr %p.d
  %i3.n = add nuw nsw i64 %i3, 1
  %c3 = icmp ult i64 %i3.n, %n
  br i1 %c3, label %l3, label %exit
exit:
  ret void
}

define void @no_load_would_break_downstream_preheader_fusion(
    ptr noalias %a, ptr noalias %b, ptr noalias %c, ptr noalias %d,
    ptr noalias %e, i32 %x, i64 %n) {
entry:
  br label %l1
l1:
  %i1 = phi i64 [ 0, %entry ], [ %i1.n, %l1 ]
  %p.b1 = getelementptr inbounds i32, ptr %b, i64 %i1
  %v1 = load i32, ptr %p.b1
  %p.a1 = getelementptr inbounds i32, ptr %a, i64 %i1
  store i32 %v1, ptr %p.a1
  %i1.n = add nuw nsw i64 %i1, 1
  %c1 = icmp ult i64 %i1.n, %n
  br i1 %c1, label %l1, label %l2
l2:
  %i2 = phi i64 [ 0, %l1 ], [ %i2.n, %l2 ]
  %p.c = getelementptr inbounds i32, ptr %c, i64 %i2
  store i32 %x, ptr %p.c
  %i2.n = add nuw nsw i64 %i2, 1
  %c2 = icmp ult i64 %i2.n, %n
  br i1 %c2, label %l2, label %l3
l3:
  %i3 = phi i64 [ 0, %l2 ], [ %i3.n, %l3 ]
  %p.b3 = getelementptr inbounds i32, ptr %b, i64 %i3
  %v3 = load i32, ptr %p.b3
  %p.d3 = getelementptr inbounds i32, ptr %d, i64 %i3
  store i32 %v3, ptr %p.d3
  %i3.n = add nuw nsw i64 %i3, 1
  %c3 = icmp ult i64 %i3.n, %n
  br i1 %c3, label %l3, label %l4.ph
l4.ph:
  %a0 = load i32, ptr %a
  br label %l4
l4:
  %i4 = phi i64 [ 0, %l4.ph ], [ %i4.n, %l4 ]
  %p.d4 = getelementptr inbounds i32, ptr %d, i64 %i4
  %vd = load i32, ptr %p.d4
  %sum = add i32 %vd, %a0
  %p.e = getelementptr inbounds i32, ptr %e, i64 %i4
  store i32 %sum, ptr %p.e
  %i4.n = add nuw nsw i64 %i4, 1
  %c4 = icmp ult i64 %i4.n, %n
  br i1 %c4, label %l4, label %exit
exit:
  ret void
}
