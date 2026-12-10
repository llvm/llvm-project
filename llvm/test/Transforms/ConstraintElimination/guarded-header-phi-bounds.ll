; RUN: opt -passes=constraint-elimination -S %s | FileCheck %s

define i8 @bitset_outer_phi_sadd_folds_i8(i8 %bound, i1 %c1, i1 %c2) {
; CHECK-LABEL: define i8 @bitset_outer_phi_sadd_folds_i8(
; CHECK:       advance:
; CHECK-NEXT:    %wo = call { i8, i1 } @llvm.sadd.with.overflow.i8(i8 %i, i8 1)
; CHECK-NEXT:    %ovf = extractvalue { i8, i1 } %wo, 1
; CHECK-NEXT:    br i1 %ovf, label %trap, label %inner
;
entry:
  br label %outer

outer:
  %i = phi i8 [ 0, %entry ], [ %sink, %latch ]
  br i1 %c1, label %advance, label %latch

advance:
  %wo = call { i8, i1 } @llvm.sadd.with.overflow.i8(i8 %i, i8 1)
  %ovf = extractvalue { i8, i1 } %wo, 1
  br i1 %ovf, label %trap, label %inner

inner:
  %cur = phi { i8, i1 } [ %wo, %advance ], [ %wo2, %inner_next ]
  %idx = extractvalue { i8, i1 } %cur, 0
  %cmp = icmp slt i8 %idx, %bound
  br i1 %cmp, label %check, label %exit

check:
  br i1 %c2, label %inner_next, label %latch

inner_next:
  %wo2 = call { i8, i1 } @llvm.sadd.with.overflow.i8(i8 %idx, i8 1)
  %ovf2 = extractvalue { i8, i1 } %wo2, 1
  br i1 %ovf2, label %trap, label %inner

latch:
  %sink = phi i8 [ %i, %outer ], [ %idx, %check ]
  br label %outer

exit:
  ret i8 %idx

trap:
  ret i8 -1
}

define i8 @guarded_header_phi_sle_lshr2_bound_folds(i8 %raw_bound, i1 %c1) {
; CHECK-LABEL: define i8 @guarded_header_phi_sle_lshr2_bound_folds(
; CHECK:       outer:
; CHECK-NEXT:    %i = phi i8 [ 0, %entry ], [ %next, %body ]
; CHECK-NEXT:    %wo = call { i8, i1 } @llvm.sadd.with.overflow.i8(i8 %i, i8 1)
; CHECK-NEXT:    %next = extractvalue { i8, i1 } %wo, 0
; CHECK-NEXT:    %ovf = extractvalue { i8, i1 } %wo, 1
; CHECK-NEXT:    br i1 %ovf, label %trap, label %guard
;
entry:
  %bound = lshr i8 %raw_bound, 2
  br label %outer

outer:
  %i = phi i8 [ 0, %entry ], [ %next, %body ]
  %wo = call { i8, i1 } @llvm.sadd.with.overflow.i8(i8 %i, i8 1)
  %next = extractvalue { i8, i1 } %wo, 0
  %ovf = extractvalue { i8, i1 } %wo, 1
  br i1 %ovf, label %trap, label %guard

guard:
  %cmp = icmp sle i8 %next, %bound
  br i1 %cmp, label %body, label %exit

body:
  br i1 %c1, label %outer, label %exit

exit:
  ret i8 %next

trap:
  ret i8 -1
}

define i8 @guarded_header_phi_sle_lshr1_smax_no_fold(i8 %raw_bound, i1 %c1) {
; CHECK-LABEL: define i8 @guarded_header_phi_sle_lshr1_smax_no_fold(
; CHECK:       outer:
; CHECK-NEXT:    %i = phi i8 [ 0, %entry ], [ %next, %body ]
; CHECK-NEXT:    %wo = call { i8, i1 } @llvm.sadd.with.overflow.i8(i8 %i, i8 1)
; CHECK-NEXT:    %next = extractvalue { i8, i1 } %wo, 0
; CHECK-NEXT:    %ovf = extractvalue { i8, i1 } %wo, 1
; CHECK-NEXT:    br i1 %ovf, label %trap, label %guard
;
entry:
  %bound = lshr i8 %raw_bound, 1
  br label %outer

outer:
  %i = phi i8 [ 0, %entry ], [ %next, %body ]
  %wo = call { i8, i1 } @llvm.sadd.with.overflow.i8(i8 %i, i8 1)
  %next = extractvalue { i8, i1 } %wo, 0
  %ovf = extractvalue { i8, i1 } %wo, 1
  br i1 %ovf, label %trap, label %guard

guard:
  %cmp = icmp sle i8 %next, %bound
  br i1 %cmp, label %body, label %exit

body:
  br i1 %c1, label %outer, label %exit

exit:
  ret i8 %next

trap:
  ret i8 -1
}

define i8 @guarded_header_phi_undef_start_no_fold(i8 %bound, i1 %c1) {
; CHECK-LABEL: define i8 @guarded_header_phi_undef_start_no_fold(
; CHECK:       outer:
; CHECK-NEXT:    %i = phi i8 [ %start, %entry ], [ %next, %body ]
; CHECK-NEXT:    %wo = call { i8, i1 } @llvm.sadd.with.overflow.i8(i8 %i, i8 1)
; CHECK-NEXT:    %next = extractvalue { i8, i1 } %wo, 0
; CHECK-NEXT:    %ovf = extractvalue { i8, i1 } %wo, 1
; CHECK-NEXT:    br i1 %ovf, label %trap, label %guard
;
entry:
  %start = and i8 undef, -128
  br label %outer

outer:
  %i = phi i8 [ %start, %entry ], [ %next, %body ]
  %wo = call { i8, i1 } @llvm.sadd.with.overflow.i8(i8 %i, i8 1)
  %next = extractvalue { i8, i1 } %wo, 0
  %ovf = extractvalue { i8, i1 } %wo, 1
  br i1 %ovf, label %trap, label %guard

guard:
  %cmp = icmp slt i8 %next, %bound
  br i1 %cmp, label %body, label %exit

body:
  br i1 %c1, label %outer, label %exit

exit:
  %fr = freeze i8 %next
  ret i8 %fr

trap:
  ret i8 -1
}

define i8 @guarded_header_phi_undef_leaf_no_fold(i8 %bound, i1 %c1) {
; CHECK-LABEL: define i8 @guarded_header_phi_undef_leaf_no_fold(
; CHECK:       outer:
; CHECK-NEXT:    %i = phi i8 [ 0, %entry ], [ %u, %body ]
; CHECK-NEXT:    %wo = call { i8, i1 } @llvm.sadd.with.overflow.i8(i8 %i, i8 1)
; CHECK-NEXT:    %r = extractvalue { i8, i1 } %wo, 0
; CHECK-NEXT:    %ovf = extractvalue { i8, i1 } %wo, 1
; CHECK-NEXT:    br i1 %ovf, label %trap, label %guard
;
entry:
  br label %outer

outer:
  %i = phi i8 [ 0, %entry ], [ %u, %body ]
  %wo = call { i8, i1 } @llvm.sadd.with.overflow.i8(i8 %i, i8 1)
  %r = extractvalue { i8, i1 } %wo, 0
  %ovf = extractvalue { i8, i1 } %wo, 1
  br i1 %ovf, label %trap, label %guard

guard:
  %u = and i8 undef, -128
  %cmp = icmp slt i8 %u, %bound
  br i1 %cmp, label %body, label %exit

body:
  br i1 %c1, label %outer, label %exit

exit:
  %fr = freeze i8 %r
  ret i8 %fr

trap:
  ret i8 -1
}

define i8 @guarded_header_phi_sle_unknown_bound_no_fold(i8 %bound, i1 %c1) {
; CHECK-LABEL: define i8 @guarded_header_phi_sle_unknown_bound_no_fold(
; CHECK:       outer:
; CHECK-NEXT:    %i = phi i8 [ 0, %entry ], [ %next, %body ]
; CHECK-NEXT:    %wo = call { i8, i1 } @llvm.sadd.with.overflow.i8(i8 %i, i8 1)
; CHECK-NEXT:    %next = extractvalue { i8, i1 } %wo, 0
; CHECK-NEXT:    %ovf = extractvalue { i8, i1 } %wo, 1
; CHECK-NEXT:    br i1 %ovf, label %trap, label %guard
;
entry:
  br label %outer

outer:
  %i = phi i8 [ 0, %entry ], [ %next, %body ]
  %wo = call { i8, i1 } @llvm.sadd.with.overflow.i8(i8 %i, i8 1)
  %next = extractvalue { i8, i1 } %wo, 0
  %ovf = extractvalue { i8, i1 } %wo, 1
  br i1 %ovf, label %trap, label %guard

guard:
  %cmp = icmp sle i8 %next, %bound
  br i1 %cmp, label %body, label %exit

body:
  br i1 %c1, label %outer, label %exit

exit:
  ret i8 %next

trap:
  ret i8 -1
}

define i8 @guarded_header_phi_unguarded_leaf_no_fold(i8 %bound, i1 %c1, i1 %c2) {
; CHECK-LABEL: define i8 @guarded_header_phi_unguarded_leaf_no_fold(
; CHECK:       outer:
; CHECK-NEXT:    %i = phi i8 [ 0, %entry ], [ %sink, %latch ]
; CHECK-NEXT:    %wo = call { i8, i1 } @llvm.sadd.with.overflow.i8(i8 %i, i8 1)
; CHECK-NEXT:    %next = extractvalue { i8, i1 } %wo, 0
; CHECK-NEXT:    %ovf = extractvalue { i8, i1 } %wo, 1
; CHECK-NEXT:    br i1 %ovf, label %trap, label %split
;
entry:
  br label %outer

outer:
  %i = phi i8 [ 0, %entry ], [ %sink, %latch ]
  %wo = call { i8, i1 } @llvm.sadd.with.overflow.i8(i8 %i, i8 1)
  %next = extractvalue { i8, i1 } %wo, 0
  %ovf = extractvalue { i8, i1 } %wo, 1
  br i1 %ovf, label %trap, label %split

split:
  br i1 %c1, label %guarded, label %unguarded

guarded:
  %cmp = icmp slt i8 %next, %bound
  br i1 %cmp, label %latch, label %exit

unguarded:
  br label %latch

latch:
  %sink = phi i8 [ %next, %guarded ], [ %next, %unguarded ]
  br i1 %c2, label %outer, label %exit

exit:
  ret i8 %next

trap:
  ret i8 -1
}

define i8 @guarded_header_phi_switch_pred_same_start_folds(i8 %sel, i8 %bound, i1 %c1) {
; CHECK-LABEL: define i8 @guarded_header_phi_switch_pred_same_start_folds(
; CHECK:       outer:
; CHECK-NEXT:    %i = phi i8 [ 0, %entry ], [ 0, %entry ], [ 0, %entry ], [ %next, %body ]
; CHECK-NEXT:    %wo = call { i8, i1 } @llvm.sadd.with.overflow.i8(i8 %i, i8 1)
; CHECK-NEXT:    %next = extractvalue { i8, i1 } %wo, 0
; CHECK-NEXT:    %ovf = extractvalue { i8, i1 } %wo, 1
; CHECK-NEXT:    br i1 %ovf, label %trap, label %guard
;
entry:
  switch i8 %sel, label %outer [
    i8 0, label %outer
    i8 1, label %outer
  ]

outer:
  %i = phi i8 [ 0, %entry ], [ 0, %entry ], [ 0, %entry ], [ %next, %body ]
  %wo = call { i8, i1 } @llvm.sadd.with.overflow.i8(i8 %i, i8 1)
  %next = extractvalue { i8, i1 } %wo, 0
  %ovf = extractvalue { i8, i1 } %wo, 1
  br i1 %ovf, label %trap, label %guard

guard:
  %cmp = icmp slt i8 %next, %bound
  br i1 %cmp, label %body, label %exit

body:
  br i1 %c1, label %outer, label %exit

exit:
  ret i8 %next

trap:
  ret i8 -1
}

define i8 @guarded_header_phi_poison_start_no_fold(i8 noundef %arg, i8 %bound, i1 %c1) {
; CHECK-LABEL: define i8 @guarded_header_phi_poison_start_no_fold(
; CHECK:       outer:
; CHECK-NEXT:    %i = phi i8 [ %start, %entry ], [ %next, %body ]
; CHECK-NEXT:    %wo = call { i8, i1 } @llvm.sadd.with.overflow.i8(i8 %i, i8 1)
; CHECK-NEXT:    %next = extractvalue { i8, i1 } %wo, 0
; CHECK-NEXT:    %ovf = extractvalue { i8, i1 } %wo, 1
; CHECK-NEXT:    br i1 %ovf, label %trap, label %guard
;
entry:
  %nn = icmp sge i8 %arg, 0
  call void @llvm.assume(i1 %nn)
  %start = sub nsw i8 -120, %arg
  br label %outer

outer:
  %i = phi i8 [ %start, %entry ], [ %next, %body ]
  %wo = call { i8, i1 } @llvm.sadd.with.overflow.i8(i8 %i, i8 1)
  %next = extractvalue { i8, i1 } %wo, 0
  %ovf = extractvalue { i8, i1 } %wo, 1
  br i1 %ovf, label %trap, label %guard

guard:
  %cmp = icmp slt i8 %next, %bound
  br i1 %cmp, label %body, label %exit

body:
  br i1 %c1, label %outer, label %exit

exit:
  ret i8 %next

trap:
  ret i8 -1
}

define i8 @guarded_header_phi_nonpoison_start_folds(i8 noundef %arg, i8 %bound, i1 %c1) {
; CHECK-LABEL: define i8 @guarded_header_phi_nonpoison_start_folds(
; CHECK:       outer:
; CHECK-NEXT:    %i = phi i8 [ %arg, %entry ], [ %next, %body ]
; CHECK-NEXT:    %wo = call { i8, i1 } @llvm.sadd.with.overflow.i8(i8 %i, i8 1)
; CHECK-NEXT:    %next = extractvalue { i8, i1 } %wo, 0
; CHECK-NEXT:    %ovf = extractvalue { i8, i1 } %wo, 1
; CHECK-NEXT:    br i1 %ovf, label %trap, label %guard
;
entry:
  %ac = icmp sle i8 %arg, 100
  call void @llvm.assume(i1 %ac)
  br label %outer

outer:
  %i = phi i8 [ %arg, %entry ], [ %next, %body ]
  %wo = call { i8, i1 } @llvm.sadd.with.overflow.i8(i8 %i, i8 1)
  %next = extractvalue { i8, i1 } %wo, 0
  %ovf = extractvalue { i8, i1 } %wo, 1
  br i1 %ovf, label %trap, label %guard

guard:
  %cmp = icmp slt i8 %next, %bound
  br i1 %cmp, label %body, label %exit

body:
  br i1 %c1, label %outer, label %exit

exit:
  ret i8 %next

trap:
  ret i8 -1
}

define i8 @guarded_header_phi_branch_guarded_start_folds(i8 noundef %c, i8 %n, i1 %c1, i1 %c2) {
; CHECK-LABEL: define i8 @guarded_header_phi_branch_guarded_start_folds(
; CHECK:       step:
; CHECK-NEXT:    %wo = call { i8, i1 } @llvm.sadd.with.overflow.i8(i8 %i, i8 1)
; CHECK-NEXT:    %next = extractvalue { i8, i1 } %wo, 0
; CHECK-NEXT:    %ovf = extractvalue { i8, i1 } %wo, 1
; CHECK-NEXT:    br i1 %ovf, label %trap, label %check
;
entry:
  %big = icmp sgt i8 %c, 100
  br i1 %big, label %exit, label %loop

loop:
  %i = phi i8 [ %c, %entry ], [ %merge, %latch ]
  br i1 %c1, label %step, label %latch

step:
  %wo = call { i8, i1 } @llvm.sadd.with.overflow.i8(i8 %i, i8 1)
  %next = extractvalue { i8, i1 } %wo, 0
  %ovf = extractvalue { i8, i1 } %wo, 1
  br i1 %ovf, label %trap, label %check

check:
  %cmp = icmp slt i8 %next, %n
  br i1 %cmp, label %latch, label %exit

latch:
  %merge = phi i8 [ %next, %check ], [ %i, %loop ]
  br i1 %c2, label %loop, label %exit

exit:
  ret i8 0

trap:
  ret i8 -1
}

define i8 @guarded_header_phi_unguarded_start_no_fold(i8 noundef %c, i8 %n, i1 %c1, i1 %c2) {
; CHECK-LABEL: define i8 @guarded_header_phi_unguarded_start_no_fold(
; CHECK:       step:
; CHECK-NEXT:    %wo = call { i8, i1 } @llvm.sadd.with.overflow.i8(i8 %i, i8 1)
; CHECK-NEXT:    %next = extractvalue { i8, i1 } %wo, 0
; CHECK-NEXT:    %ovf = extractvalue { i8, i1 } %wo, 1
; CHECK-NEXT:    br i1 %ovf, label %trap, label %check
;
entry:
  br label %loop

loop:
  %i = phi i8 [ %c, %entry ], [ %merge, %latch ]
  br i1 %c1, label %step, label %latch

step:
  %wo = call { i8, i1 } @llvm.sadd.with.overflow.i8(i8 %i, i8 1)
  %next = extractvalue { i8, i1 } %wo, 0
  %ovf = extractvalue { i8, i1 } %wo, 1
  br i1 %ovf, label %trap, label %check

check:
  %cmp = icmp slt i8 %next, %n
  br i1 %cmp, label %latch, label %exit

latch:
  %merge = phi i8 [ %next, %check ], [ %i, %loop ]
  br i1 %c2, label %loop, label %exit

exit:
  ret i8 0

trap:
  ret i8 -1
}
