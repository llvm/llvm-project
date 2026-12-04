; RUN: opt -passes=irce -irce-skip-profitability-checks \
; RUN:   -irce-allow-narrow-latch=false -verify-analysis-invalidation -S \
; RUN:   < %s | FileCheck %s --check-prefix=NARROW

; Parsing the loop structure and computing the exit limits may materialize
; SCEVs in the preheader before all bail-out points have been passed. If a
; later check fails, those speculative instructions must be removed before
; IRCE reports that it did not change the function.

declare void @sideeffect()

; IRCE canonicalizes range-check branches before calculating the constrained
; subranges. If mismatched types make that calculation fail, the branch
; inversion must still be reported as a change.

define void @inversion_before_subrange_failure() {
; NARROW-LABEL: define void @inversion_before_subrange_failure(
; NARROW: %range.check.failed = icmp slt i64 %iv, 100
; NARROW-NEXT: br i1 %range.check.failed, label %backedge, label %check.failed
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %backedge ]
  %range.check.failed = icmp sge i64 %iv, 100
  br i1 %range.check.failed, label %check.failed, label %backedge

backedge:
  %iv.next = add i64 %iv, 1
  %narrow.iv = trunc i64 %iv.next to i32
  %latch.cond = icmp slt i32 %narrow.iv, 100
  br i1 %latch.cond, label %loop, label %exit

exit:
  ret void

check.failed:
  ret void
}

!0 = !{i64 0, i64 100}
