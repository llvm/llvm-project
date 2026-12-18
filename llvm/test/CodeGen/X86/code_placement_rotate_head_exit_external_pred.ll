; Regression test for the MachineBlockPlacement::rotateLoop() degenerate-rotation
; defect (H1), variant with a NON-ENTRY external predecessor of the exit target.
;
; Same degenerate shape as code_placement_rotate_head_exit_h1.ll (two-block loop
; {h, b}, back edge b -> h, findBestLoopExit() selects the loop HEADER h as the
; exiting block, so Top == ExitingBB and the "rotation" is degenerate), but the
; predecessor outside the loop that pulls the exit target x in front of the loop
; is the intermediate block p, NOT the entry block.
;
; The point of this variant is to exercise the fix's "exit target is reachable
; exclusively from within the loop" test for an arbitrary external predecessor,
; not just entry.  entry prefers p (4/5), and p falls through to x, so x is laid
; out before the loop and the exit edge h -> x can never become a physical
; fall-through; the unfixed rotateLoop() would still rotate, destroying the hot
; in-loop fall-through h -> b.  The fix refuses the rotation, so h falls through
; to b.
;
; The profile-aware path (-precise-rotation-cost, rotateLoopWithProfile) is a
; separate code path that the fix does not touch; it already refused this
; rotation, so both arms pin the same (unrotated) layout.

; RUN: llc -mtriple=x86_64-linux -o - < %s | FileCheck %s
; RUN: llc -mtriple=x86_64-linux -o - -precise-rotation-cost < %s | FileCheck %s -check-prefix=CHECK-PROFILE

declare void @consume(i32)
@ctr = internal global i32 0, align 4

define i32 @external_pred_exit(i32 %a) !prof !0 {
entry:
  %v0 = load volatile i32, ptr @ctr, align 4
  %u0 = add i32 %v0, 0
  call void @consume(i32 %u0)
  %c0 = icmp eq i32 %v0, -1
; CHECK-LABEL: external_pred_exit:
; CHECK:       # %entry
; entry prefers p (4/5), so p is laid out right after entry.
; CHECK:       # %p
; p falls through to x, so the exit target x is laid out before the loop even
; though the external predecessor is p, not entry.
; CHECK:       # %x
; CHECK:       # %h
; The header must fall through to the latch: an unconditional jmp between them
; means the degenerate rotation moved the head to the bottom of the chain.
; CHECK-NOT:   jmp
; CHECK:       # %b
;
; CHECK-PROFILE-LABEL: external_pred_exit:
; CHECK-PROFILE:       # %entry
; CHECK-PROFILE:       # %p
; CHECK-PROFILE:       # %x
; CHECK-PROFILE:       # %h
; CHECK-PROFILE-NOT:   jmp
; CHECK-PROFILE:       # %b
  br i1 %c0, label %h, label %p, !prof !1

h:
  %v1 = load volatile i32, ptr @ctr, align 4
  %u1 = add i32 %v1, 1
  call void @consume(i32 %u1)
  %c1 = icmp eq i32 %v1, -1
  br i1 %c1, label %b, label %x, !prof !2

b:
  %v2 = load volatile i32, ptr @ctr, align 4
  %u2 = add i32 %v2, 2
  call void @consume(i32 %u2)
  %c2 = icmp eq i32 %v2, -1
  br i1 %c2, label %h, label %x, !prof !3

p:
  %v3 = load volatile i32, ptr @ctr, align 4
  %u3 = add i32 %v3, 3
  call void @consume(i32 %u3)
  br label %x

x:
  %v4 = load volatile i32, ptr @ctr, align 4
  %u4 = add i32 %v4, 4
  call void @consume(i32 %u4)
  ret i32 %u4
}

!0 = !{!"function_entry_count", i64 100000}
!1 = !{!"branch_weights", i32 1, i32 4}
!2 = !{!"branch_weights", i32 1, i32 1}
!3 = !{!"branch_weights", i32 1, i32 7}
