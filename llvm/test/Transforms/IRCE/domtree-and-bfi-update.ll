; RUN: opt -passes='require<block-freq>,require<branch-prob>,irce' -verify-dom-info -verify-loop-info -verify-analysis-invalidation -irce-print-changed-loops -disable-output < %s 2>&1 | FileCheck %s --check-prefix=CHECK-CHANGED
; RUN: opt -passes=irce -verify-dom-info -verify-loop-info -verify-analysis-invalidation -debug-pass-manager -disable-output < %s 2>&1 | FileCheck %s --check-prefix=CHECK-PM
; RUN: opt -passes=irce -irce-skip-profitability-checks -verify-dom-info -verify-loop-info -verify-analysis-invalidation -debug-pass-manager -disable-output < %s 2>&1 | FileCheck %s --check-prefix=CHECK-SKIP

; Verify that BlockFrequencyAnalysis is computed at most once per function
; (never recomputed after constraining each loop), and skipped entirely when
; -irce-skip-profitability-checks is set.

; CHECK-CHANGED: irce: in function multiple_sibling_loops: constrained Loop at depth 1 containing: %loop1
; CHECK-CHANGED: irce: in function multiple_sibling_loops: constrained Loop at depth 1 containing: %loop2
; CHECK-CHANGED: irce: in function multiple_sibling_loops: constrained Loop at depth 1 containing: %loop3
; CHECK-CHANGED: irce: in function pre_and_post_with_external_merge: constrained Loop at depth 1 containing: %loop
; CHECK-CHANGED: irce: in function preloop_only_external_dom: constrained Loop at depth 1 containing: %loop
; CHECK-CHANGED: irce: in function nested_loops_both_constrained: constrained Loop at depth 2 containing: %inner
; CHECK-CHANGED: irce: in function nested_loops_both_constrained: constrained Loop at depth 1 containing: %outer

; CHECK-PM-LABEL: Running pass: IRCEPass on multiple_sibling_loops
; CHECK-PM: Running analysis: BlockFrequencyAnalysis on multiple_sibling_loops
; CHECK-PM: Running analysis: CycleAnalysis on multiple_sibling_loops
; CHECK-PM-NOT: Running analysis: BlockFrequencyAnalysis on multiple_sibling_loops
; CHECK-PM-NOT: Running analysis: CycleAnalysis on multiple_sibling_loops
; CHECK-PM: Invalidating analysis: BlockFrequencyAnalysis on multiple_sibling_loops
; CHECK-PM-LABEL: Running pass: IRCEPass on pre_and_post_with_external_merge
; CHECK-PM: Running analysis: BlockFrequencyAnalysis on pre_and_post_with_external_merge
; CHECK-PM-NOT: Running analysis: BlockFrequencyAnalysis on pre_and_post_with_external_merge
; CHECK-PM-NOT: Running analysis: CycleAnalysis on pre_and_post_with_external_merge
; CHECK-PM: Invalidating analysis: BlockFrequencyAnalysis on pre_and_post_with_external_merge
; CHECK-PM-LABEL: Running pass: IRCEPass on nested_loops_both_constrained
; CHECK-PM: Running analysis: BlockFrequencyAnalysis on nested_loops_both_constrained
; CHECK-PM: Running analysis: CycleAnalysis on nested_loops_both_constrained
; CHECK-PM-NOT: Running analysis: BlockFrequencyAnalysis on nested_loops_both_constrained
; CHECK-PM-NOT: Running analysis: CycleAnalysis on nested_loops_both_constrained
; CHECK-PM: Invalidating analysis: BlockFrequencyAnalysis on nested_loops_both_constrained

; CHECK-SKIP-NOT: Running analysis: BlockFrequencyAnalysis

define void @multiple_sibling_loops(ptr %arr, ptr %len_ptr, i32 %n) {
entry:
  %len = load i32, ptr %len_ptr, !range !0
  %guard = icmp sgt i32 %n, 0
  br i1 %guard, label %loop1.ph, label %exit

loop1.ph:
  br label %loop1

loop1:
  %i1 = phi i32 [ 0, %loop1.ph ], [ %i1.next, %loop1.inbounds ]
  %i1.next = add i32 %i1, 1
  %c1 = icmp slt i32 %i1, %len
  br i1 %c1, label %loop1.inbounds, label %oob, !prof !1

loop1.inbounds:
  %p1 = getelementptr i32, ptr %arr, i32 %i1
  store i32 1, ptr %p1
  %next1 = icmp slt i32 %i1.next, %n
  br i1 %next1, label %loop1, label %loop2.ph

loop2.ph:
  br label %loop2

loop2:
  %i2 = phi i32 [ 0, %loop2.ph ], [ %i2.next, %loop2.inbounds ]
  %i2.next = add i32 %i2, 1
  %c2 = icmp slt i32 %i2, %len
  br i1 %c2, label %loop2.inbounds, label %oob, !prof !1

loop2.inbounds:
  %p2 = getelementptr i32, ptr %arr, i32 %i2
  store i32 2, ptr %p2
  %next2 = icmp slt i32 %i2.next, %n
  br i1 %next2, label %loop2, label %loop3.ph

loop3.ph:
  br label %loop3

loop3:
  %i3 = phi i32 [ 0, %loop3.ph ], [ %i3.next, %loop3.inbounds ]
  %i3.next = add i32 %i3, 1
  %c3 = icmp slt i32 %i3, %len
  br i1 %c3, label %loop3.inbounds, label %oob, !prof !1

loop3.inbounds:
  %p3 = getelementptr i32, ptr %arr, i32 %i3
  store i32 3, ptr %p3
  %next3 = icmp slt i32 %i3.next, %n
  br i1 %next3, label %loop3, label %exit

oob:
  ret void

exit:
  ret void
}

; Loop needing both preloop and postloop, with an internal diamond and external
; blocks dominated both by an internal block (%oob) and by the header (%merge).
define i32 @pre_and_post_with_external_merge(ptr %arr, ptr %len_ptr, i32 %start, i32 %n, i1 %flag) {
entry:
  %len = load i32, ptr %len_ptr, !range !0
  %guard = icmp slt i32 %start, %n
  br i1 %guard, label %loop.ph, label %early_exit

loop.ph:
  br label %loop

loop:
  %idx = phi i32 [ %start, %loop.ph ], [ %idx.next, %latch ]
  %idx.next = add i32 %idx, 1
  %abc.hi = icmp slt i32 %idx, %len
  %abc.lo = icmp sge i32 %idx, 0
  %abc = and i1 %abc.hi, %abc.lo
  br i1 %abc, label %in.bounds, label %oob, !prof !1

in.bounds:
  br i1 %flag, label %then, label %else

then:
  %addr1 = getelementptr i32, ptr %arr, i32 %idx
  store i32 1, ptr %addr1
  br label %latch

else:
  %addr2 = getelementptr i32, ptr %arr, i32 %idx
  store i32 2, ptr %addr2
  br label %latch

latch:
  %next = icmp slt i32 %idx.next, %n
  br i1 %next, label %loop, label %normal_exit

oob:
  br label %merge

normal_exit:
  br label %merge

merge:
  %res = phi i32 [ 0, %normal_exit ], [ -1, %oob ]
  ret i32 %res

early_exit:
  ret i32 1
}

; Decrementing loop needing only a preloop, with external blocks dominated by
; the loop.
define i32 @preloop_only_external_dom(ptr %arr, ptr %len_ptr) {
entry:
  %len = load i32, ptr %len_ptr, !range !0
  br label %loop

loop:
  %idx = phi i32 [ 2147483647, %entry ], [ %idx.next, %in.bounds ]
  %idx.next = add i32 %idx, -1
  %abc = icmp slt i32 %idx, %len
  br i1 %abc, label %in.bounds, label %oob, !prof !1

in.bounds:
  %addr = getelementptr i32, ptr %arr, i32 %idx
  store i32 0, ptr %addr
  %next = icmp sgt i32 %idx.next, -1
  br i1 %next, label %loop, label %normal_exit

oob:
  br label %merge

normal_exit:
  br label %merge

merge:
  %res = phi i32 [ 0, %normal_exit ], [ -1, %oob ]
  ret i32 %res
}

; Nested loops where both inner and outer loops are constrained; exercises
; preserving BFI across inner loop constraining and cloning a loop with a
; subloop in DominatorTree updates.
define void @nested_loops_both_constrained(ptr %arr, ptr %len_ptr, i32 %n, i32 %m) {
entry:
  %len = load i32, ptr %len_ptr, !range !0
  %guard = icmp sgt i32 %n, 0
  br i1 %guard, label %outer.ph, label %exit

outer.ph:
  br label %outer

outer:
  %i = phi i32 [ 0, %outer.ph ], [ %i.next, %outer.latch ]
  %i.next = add i32 %i, 1
  %outer.abc = icmp slt i32 %i, %len
  br i1 %outer.abc, label %outer.inbounds, label %oob, !prof !2

outer.inbounds:
  %inner.guard = icmp sgt i32 %m, 0
  br i1 %inner.guard, label %inner.ph, label %outer.latch

inner.ph:
  br label %inner

inner:
  %j = phi i32 [ 0, %inner.ph ], [ %j.next, %inner.inbounds ]
  %j.next = add i32 %j, 1
  %inner.abc = icmp slt i32 %j, %len
  br i1 %inner.abc, label %inner.inbounds, label %oob, !prof !2

inner.inbounds:
  %addr = getelementptr i32, ptr %arr, i32 %j
  store i32 %i, ptr %addr
  %inner.next = icmp slt i32 %j.next, %m
  br i1 %inner.next, label %inner, label %outer.latch

outer.latch:
  %outer.next = icmp slt i32 %i.next, %n
  br i1 %outer.next, label %outer, label %exit, !prof !1

oob:
  ret void

exit:
  ret void
}

!0 = !{i32 0, i32 2147483647}
!1 = !{!"branch_weights", i32 128, i32 4}
!2 = !{!"branch_weights", i32 10000, i32 1}
