; Regression test for ExitTarget/ExitFreq consistency in the
; MachineBlockPlacement::rotateLoop() degenerate-rotation guard (V1 fix).
;
; Shape: two-block loop L = {L_header, L_latch} with back edge L_latch ->
; L_header.  L_header ends in an indirectbr whose targets are a looping
; successor (L_latch), an exit target B0 whose ONLY predecessor is L_header
; (so B0 follows the loop), and M_body, the body of a sibling top-level loop
; M (so M_body does NOT follow the loop; its predecessor M_header is outside
; L).  The loop header is the exit block itself, so a rotation would be the
; degenerate [Top == ExitingBB] kind controlled by the guard.
;
; findBestLoopExit() picks the winner edge L_header -> M_body: both exiting
; edges have the SAME frequency, and the one-sided loop-depth clause
; (SuccLoopDepth 1 > BestExitLoopDepth 0) overwrites the earlier B0 winner.
; ExitFreq is the frequency of the M_body edge.  A guard that re-derives the
; exit target with its own first-strict-max rule picks B0 instead (tie-break
; by successor order) and grants Gain = ExitFreq on the strength of B0
; following the loop, although ExitFreq belongs to the M_body edge whose
; target does NOT follow the loop -- flipping the decision to "rotate".
;
; With the fix (ExitTarget threaded out of findBestLoopExit together with
; ExitFreq), the guard evaluates the winner edge L_header -> M_body: M_body
; has the external predecessor M_header, so ExitTargetFollowsLoop = false,
; Gain = backedge term only, which equals the Loss on the same header <->
; latch edge exactly; Gain <= Loss => the rotation is skipped and L_header
; stays at the TOP of the chain.
;
; The observed edge probabilities are pinned empirically (do not assume a
; uniform split for indirectbr successors: BranchProbabilityInfo substitutes
; real edge probabilities when profile data is present).
;
; RUN: llc -mtriple=x86_64-linux -o - < %s | FileCheck %s
; RUN: llc -mtriple=x86_64-linux -o - -precise-rotation-cost < %s | FileCheck %s -check-prefix=CHECK-PROFILE

declare void @consume(i32)
@ctr = internal global i32 0, align 4

define i32 @indirectbr_exit_tie(i32 %n, ptr %p) !prof !0 {
entry:
  %v0 = load volatile i32, ptr @ctr, align 4
  %u0 = add i32 %v0, 0
  call void @consume(i32 %u0)
  %c0 = icmp eq i32 %v0, -1
  br i1 %c0, label %L_header, label %sink_hi, !prof !1

L_header:
  %v1 = load volatile i32, ptr @ctr, align 4
  %u1 = add i32 %v1, 1
  call void @consume(i32 %u1)
  indirectbr ptr %p, [ label %L_latch, label %B0, label %M_body ]

L_latch:
  %v2 = load volatile i32, ptr @ctr, align 4
  %u2 = add i32 %v2, 2
  call void @consume(i32 %u2)
  br label %L_header

M_header:
  %v4 = load volatile i32, ptr @ctr, align 4
  %u4 = add i32 %v4, 4
  call void @consume(i32 %u4)
  br label %M_body

M_body:
  %v5 = load volatile i32, ptr @ctr, align 4
  %u5 = add i32 %v5, 5
  call void @consume(i32 %u5)
  br label %M_header

sink_hi:
  %v6 = load volatile i32, ptr @ctr, align 4
  %u6 = add i32 %v6, 6
  call void @consume(i32 %u6)
  ret i32 %u6

B0:
  %v7 = load volatile i32, ptr @ctr, align 4
  %u7 = add i32 %v7, 7
  call void @consume(i32 %u7)
  ret i32 %u7
}

; CHECK-LABEL: indirectbr_exit_tie:
; CHECK:       # %entry
; entry prefers the hot sink (9/10), so sink_hi is laid out before the loop.
; CHECK:       # %sink_hi
; V1: the guard evaluates the winner edge L_header -> M_body (ExitTarget
; follows the loop? no: external pred M_header), Gain == Loss, rotation is
; skipped, so the header stays at the TOP of the chain.
; CHECK:       # %L_header
; The indirectbr survives as BRIND at the end of the (unrotated) header.
; CHECK:       jmpq	*%rbx
; CHECK:       # %L_latch

; CHECK-PROFILE-LABEL: indirectbr_exit_tie:
; CHECK-PROFILE:       # %entry
; The -precise-rotation-cost path is untouched by the fix: it runs
; rotateLoopWithProfile(), which performs its own (different) rotation and
; produces the same layout before and after the fix.
; CHECK-PROFILE:       # %L_latch
; CHECK-PROFILE:       # %L_header
; CHECK-PROFILE:       jmpq	*%rbx

!llvm.module.flags = !{!2}

!0 = !{!"function_entry_count", i64 100000}
; entry: L_header 1/10, sink_hi 9/10 (sink_hi hotter => ViableTopFallthrough=false)
!1 = !{!"branch_weights", i32 1, i32 9}
!2 = !{i32 2, !"SDK Version", i32 1}
