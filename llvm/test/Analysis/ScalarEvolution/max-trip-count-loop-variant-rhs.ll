; RUN: opt < %s -disable-output "-passes=print<scalar-evolution>" -scalar-evolution-classify-expressions=0 2>&1 | FileCheck %s

; The end bound %n is reloaded on every iteration and the IV may wrap. A
; predicate on %n could only be checked once, before the loop, and would not
; bound the later values of %n, so no predicated count may be produced.
; Hand-written: update_analyze_test_checks.py does not emit the CHECK-NOT.
define void @loop_variant_end_bound(i32 %start, ptr %n_addr, ptr %addr) {
; CHECK-LABEL: 'loop_variant_end_bound'
; CHECK-NEXT:  Determining loop execution counts for: @loop_variant_end_bound
; CHECK-NEXT:  Loop %loop: Unpredictable backedge-taken count.
; CHECK-NEXT:  Loop %loop: Unpredictable constant max backedge-taken count.
; CHECK-NEXT:  Loop %loop: Unpredictable symbolic max backedge-taken count.
; CHECK-NOT:   Predicated
entry:
  br label %loop

loop:
  %iv = phi i32 [ %start, %entry ], [ %iv.next, %loop ]
  %acc = phi i32 [ 0, %entry ], [ %acc.next, %loop ]
  %val = load atomic i32, ptr %addr unordered, align 4
  fence acquire
  %acc.next = add i32 %acc, %val
  %iv.next = add i32 %iv, 4
  %n = load atomic i32, ptr %n_addr unordered, align 4
  %cmp = icmp slt i32 %iv.next, %n
  br i1 %cmp, label %loop, label %loop.exit

loop.exit:
  ret void
}
