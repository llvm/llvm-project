; Regression test for the MachineBlockPlacement::rotateLoop() degenerate-rotation
; defect (H1).
;
; Shape: a two-block loop {h, b} with back edge b -> h.  findBestLoopExit()
; selects the loop HEADER h as the exiting block (the exit edge h -> x is hotter
; than b -> x), so rotateLoop() sees Top == ExitingBB and the "rotation" is
; degenerate: std::rotate() moves the head behind the tail, [h, b] -> [b, h].
;
; The exit target x has a predecessor OUTSIDE the loop (entry, which prefers x
; 4/5 over h 1/5), so x is laid out BEFORE the loop and the exit edge h -> x can
; never become a physical fall-through.  The unfixed rotateLoop() nevertheless
; performed the rotation unconditionally (both existing guards are wrapped in
; `if (ViableTopFallthrough)`, which is false here), destroying the hot in-loop
; fall-through h -> b and gaining only the cold back edge b -> h.
;
; The fix counts ExitFreq as a gain only when the exit target genuinely follows
; the loop (no predecessor outside the loop block set).  Here that is false, so
; the rotation is refused and h falls through to b, as pinned below.
;
; The profile-aware path (-precise-rotation-cost, rotateLoopWithProfile) is a
; separate code path that the fix does not touch; it already refused this
; rotation, so both arms pin the same (unrotated) layout.

; RUN: llc -mtriple=x86_64-linux -o - < %s | FileCheck %s
; RUN: llc -mtriple=x86_64-linux -o - -precise-rotation-cost < %s | FileCheck %s -check-prefix=CHECK-PROFILE

declare void @consume(i32)
@ctr = internal global i32 0, align 4

define i32 @h1_head_exit(i32 %a) !prof !0 {
entry:
  %v0 = load volatile i32, ptr @ctr, align 4
  %u0 = add i32 %v0, 0
  call void @consume(i32 %u0)
  %c0 = icmp eq i32 %v0, -1
; CHECK-LABEL: h1_head_exit:
; CHECK:       # %entry
; entry prefers x (4/5), so the exit target x is laid out before the loop.
; CHECK:       # %x
; CHECK:       # %h
; The header must fall through to the latch: an unconditional jmp between them
; means the degenerate rotation moved the head to the bottom of the chain.
; CHECK-NOT:   jmp
; CHECK:       # %b
;
; CHECK-PROFILE-LABEL: h1_head_exit:
; CHECK-PROFILE:       # %entry
; CHECK-PROFILE:       # %x
; CHECK-PROFILE:       # %h
; CHECK-PROFILE-NOT:   jmp
; CHECK-PROFILE:       # %b
  br i1 %c0, label %h, label %x, !prof !1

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

x:
  %v3 = load volatile i32, ptr @ctr, align 4
  %u3 = add i32 %v3, 3
  call void @consume(i32 %u3)
  ret i32 %u3
}

!0 = !{!"function_entry_count", i64 100000}
!1 = !{!"branch_weights", i32 1, i32 4}
!2 = !{!"branch_weights", i32 1, i32 1}
!3 = !{!"branch_weights", i32 1, i32 7}
