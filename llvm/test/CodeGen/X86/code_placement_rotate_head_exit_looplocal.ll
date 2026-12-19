; Control regression test for the MachineBlockPlacement::rotateLoop()
; degenerate-rotation guard: the guard must NOT over-skip.
;
; Shape: a three-block loop {h, b, l} with back edge l -> h, and an exit target
; x that is LOOP-LOCAL — its only predecessors (h and b) are inside the loop.
; A loop-local exit target is necessarily laid out AFTER the loop chain, so the
; degenerate rotation [h, b, l] -> [b, l, h] makes the exit edge h -> x a real
; fall-through.  ExitFreq is therefore a REAL gain here and the beneficial
; rotation must be kept.
;
; entry prefers s (63/64) over the header, so hasViableTopFallthrough(h) is
; false and the rotation decision is made by the guard alone.  The fix counts
; ExitFreq exactly when the exit target follows the loop (no predecessor outside
; the loop block set) — here that holds, so the rotation is kept and h ends up
; at the bottom of the chain, falling through to x.
;
; This test pins the behaviour that the over-conservative variants break:
; dropping ExitFreq entirely, or refusing every degenerate rotation, would skip
; this rotation and lay the header out at the TOP of the chain instead.  The
; unfixed rotateLoop() also rotates here (the defect is an over-count of
; ExitFreq, not an under-count, and this shape is where the over-count happens
; to be harmless), so baseline and patched produce the SAME layout.

; RUN: llc -mtriple=x86_64-linux -o - < %s | FileCheck %s
; RUN: llc -mtriple=x86_64-linux -o - -precise-rotation-cost < %s | FileCheck %s -check-prefix=CHECK-PROFILE

declare void @consume(i32)
@ctr = internal global i32 0, align 4

define i32 @looplocal_head_exit(i32 %a) !prof !0 {
entry:
  %v0 = load volatile i32, ptr @ctr, align 4
  %u0 = add i32 %v0, 0
  call void @consume(i32 %u0)
  %c0 = icmp eq i32 %v0, -1
; CHECK-LABEL: looplocal_head_exit:
; CHECK:       # %entry
; entry prefers s (63/64), so s is laid out before the loop.
; CHECK:       # %s
; The rotated chain [b, l, h]: the hot b -> l edge is a fall-through, the back
; edge l -> h is a fall-through, and the header falls through to the loop-local
; exit target x.
; CHECK:       # %b
; CHECK:       # %l
; CHECK:       # %h
; CHECK-NOT:   jmp
; CHECK:       # %x
;
; Precise arm (-precise-rotation-cost): rotateLoopWithProfile() is a separate
; code path that the fix does not touch, so the layout is IDENTICAL on baseline
; and patched binaries (the chain is NOT rotated).
; CHECK-PROFILE-LABEL: looplocal_head_exit:
; CHECK-PROFILE:       # %entry
; CHECK-PROFILE:       # %s
; CHECK-PROFILE:       # %h
; CHECK-PROFILE:       # %b
; CHECK-PROFILE:       # %l
; CHECK-PROFILE:       # %x
  br i1 %c0, label %h, label %s, !prof !1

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
  br i1 %c2, label %l, label %x, !prof !3

l:
  %v3 = load volatile i32, ptr @ctr, align 4
  %u3 = add i32 %v3, 3
  call void @consume(i32 %u3)
  %c3 = icmp eq i32 %v3, -1
  br i1 %c3, label %h, label %x, !prof !4

x:
  %v4 = load volatile i32, ptr @ctr, align 4
  %u4 = add i32 %v4, 4
  call void @consume(i32 %u4)
  ret i32 %u4

s:
  %v5 = load volatile i32, ptr @ctr, align 4
  %u5 = add i32 %v5, 5
  call void @consume(i32 %u5)
  ret i32 %u5
}

!0 = !{!"function_entry_count", i64 100000}
!1 = !{!"branch_weights", i32 1, i32 63}
!2 = !{!"branch_weights", i32 1, i32 1}
!3 = !{!"branch_weights", i32 64, i32 1}
!4 = !{!"branch_weights", i32 1, i32 7}
