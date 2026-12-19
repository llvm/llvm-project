; Regression test for the MachineBlockPlacement::rotateLoop() degenerate-rotation
; defect (H1) in the presence of NESTED loops (an R2 edge case).
;
; Shape
; -----
; Two overlapping natural loops.  The inner loop {inner2, inner1} has header
; inner2 (back edge inner1 -> inner2); the outer loop {header, inner2} has header
; header (back edge inner2 -> header).  buildLoopChains() processes loops
; innermost-first, so the inner chain [inner2, inner1] is formed before the outer
; chain [header, inner2, inner1].
;
; For BOTH loops findBestLoopExit() selects the loop header, so rotateLoop() sees
; Top == ExitingBB (the degenerate case).  Each loop's exit target (header for the
; inner loop, hot for the outer loop) has a predecessor outside the loop block set
; (entry), so it is laid out BEFORE the loop and ExitFreq is not a real gain.  The
; fix refuses both rotations; the unfixed code performs them unconditionally.
;
; Behaviour
; ---------
; baseline (unfixed): both degenerate rotations are performed, giving the order
;   entry, hot, inner1, inner2, header.
; patched (fixed):    both rotations are refused, giving the order pinned below,
;   entry, hot, header, inner2, inner1.
;
; This test also documents the chain structure the fix relies on: the outer chain
; is [header, inner2, inner1], so the head -> second edge (header -> inner2) does
; exist and the conditional Loss query in the fix is well-defined here.  (A shape
; that appends a non-successor to the chain via the selectBestCandidateBlock()
; fallback was investigated but could not be constructed reliably; the guard for
; that case is defensive.)
;
; The profile-aware path (-precise-rotation-cost, rotateLoopWithProfile) is a
; separate code path that the fix does not touch; it is identical on baseline and
; patched, so the CHECK-PROFILE arm pins the same order on both.

; RUN: llc -mtriple=x86_64-linux -o - < %s | FileCheck %s
; RUN: llc -mtriple=x86_64-linux -o - -precise-rotation-cost < %s | FileCheck %s -check-prefix=CHECK-PROFILE

declare void @consume(i32)
@ctr = internal global i32 0, align 4

define i32 @nested_loops_probe(i32 %arg) !prof !0 {
; CHECK-LABEL: nested_loops_probe:
; CHECK:       # %entry
; CHECK:       # %hot
; The outer-loop rotation is refused: header falls through to inner2, which is
; laid out before the (now bottom) header.
; CHECK:       # %header
; CHECK:       # %inner2
; CHECK:       # %inner1
;
; Precise arm: rotateLoopWithProfile() is untouched by the fix, so the order is
; the unrotated one on both baseline and patched.
; CHECK-PROFILE-LABEL: nested_loops_probe:
; CHECK-PROFILE:       # %entry
; CHECK-PROFILE:       # %hot
; CHECK-PROFILE:       # %inner1
; CHECK-PROFILE:       # %inner2
; CHECK-PROFILE:       # %header
entry:
  %v0 = load volatile i32, ptr @ctr, align 4
  %u0 = add i32 %v0, 0
  call void @consume(i32 %u0)
  %c0 = icmp eq i32 %v0, -1
  br i1 %c0, label %header, label %hot, !prof !1

header:
  %v1 = load volatile i32, ptr @ctr, align 4
  %u1 = add i32 %v1, 1
  call void @consume(i32 %u1)
  %c1 = icmp eq i32 %v1, -1
  br i1 %c1, label %hot, label %inner2, !prof !2

inner1:
  %v2 = load volatile i32, ptr @ctr, align 4
  %u2 = add i32 %v2, 2
  call void @consume(i32 %u2)
  br label %inner2

inner2:
  %v3 = load volatile i32, ptr @ctr, align 4
  %u3 = add i32 %v3, 3
  call void @consume(i32 %u3)
  %c3 = icmp eq i32 %v3, -1
  br i1 %c3, label %header, label %inner1, !prof !3

hot:
  %v4 = load volatile i32, ptr @ctr, align 4
  %u4 = add i32 %v4, 4
  call void @consume(i32 %u4)
  ret i32 %u4
}

!0 = !{!"function_entry_count", i64 100000}
!1 = !{!"branch_weights", i32 1, i32 63}
!2 = !{!"branch_weights", i32 1, i32 63}
!3 = !{!"branch_weights", i32 1, i32 1}
