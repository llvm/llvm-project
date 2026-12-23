; RUN: opt -S -passes=sink < %s | FileCheck %s --check-prefixes=CHECK,DEFAULT
; RUN: opt -S -passes='sink<avoid-post-dominators>' < %s | FileCheck %s --check-prefixes=CHECK,AVOID

; %m is only used after the diamond. Sinking it into the merge block saves no
; execution and keeps both operands live across the diamond.
define float @no_sink_into_postdominator(float %x, float %y, i1 %c, ptr %p) {
; CHECK-LABEL: @no_sink_into_postdominator(
; CHECK-NEXT:  entry:
; AVOID-NEXT:    %m = fmul float %x, %y
; CHECK-NEXT:    br i1 %c, label %then, label %merge
; CHECK:       merge:
; DEFAULT-NEXT:  %m = fmul float %x, %y
; CHECK-NEXT:    ret float %m
;
entry:
  %m = fmul float %x, %y
  br i1 %c, label %then, label %merge

then:
  store float 0.0, ptr %p
  br label %merge

merge:
  ret float %m
}

; Both operands are live into the merge block anyway, so sinking %m there
; cannot extend any live range.
define float @sink_into_postdominator_operands_live(float %x, float %y, i1 %c,
                                                    ptr %p) {
; CHECK-LABEL: @sink_into_postdominator_operands_live(
; CHECK-NEXT:  entry:
; CHECK-NEXT:    br i1 %c, label %then, label %merge
; CHECK:       merge:
; CHECK-NEXT:    %m = fmul float %x, %y
; CHECK-NEXT:    %a = fadd float %m, %x
; CHECK-NEXT:    %b = fadd float %a, %y
; CHECK-NEXT:    ret float %b
;
entry:
  %m = fmul float %x, %y
  br i1 %c, label %then, label %merge

then:
  store float 0.0, ptr %p
  br label %merge

merge:
  %a = fadd float %m, %x
  %b = fadd float %a, %y
  ret float %b
}

; Moves into conditional blocks are checked too: sinking %m into %then would
; keep %x and %y live across %if instead of %m.
define float @no_sink_into_conditional_block(float %x, float %y, i1 %c) {
; CHECK-LABEL: @no_sink_into_conditional_block(
; CHECK-NEXT:  entry:
; AVOID-NEXT:    %m = fmul float %x, %y
; CHECK-NEXT:    br label %if
; CHECK:       then:
; DEFAULT-NEXT:  %m = fmul float %x, %y
; CHECK-NEXT:    ret float %m
;
entry:
  %m = fmul float %x, %y
  br label %if

if:
  br i1 %c, label %then, label %else

then:
  ret float %m

else:
  ret float 0.0
}

; The nearest common dominator of the uses is in a loop, so Sink walks up to
; %a, which postdominates the entry. The move into %a must be checked too.
define void @no_sink_into_postdominating_loop_ancestor(float %x, float %y,
                                                       i1 %c, ptr %p) {
; CHECK-LABEL: @no_sink_into_postdominating_loop_ancestor(
; CHECK-NEXT:  entry:
; AVOID-NEXT:    %m = fmul float %x, %y
; CHECK-NEXT:    br label %a
; CHECK:       a:
; DEFAULT-NEXT:  %m = fmul float %x, %y
; CHECK-NEXT:    br i1 %c, label %loop, label %exit
;
entry:
  %m = fmul float %x, %y
  br label %a

a:
  br i1 %c, label %loop, label %exit

loop:
  store float %m, ptr %p
  br i1 %c, label %loop, label %exit

exit:
  ret void
}

; %x and %y are used in %join, which %merge does not dominate but reaches, so
; they are live into %merge anyway and sinking %m extends nothing.
define float @sink_operands_live_through_later_join(float %x, float %y, i1 %c,
                                                    i1 %d, ptr %p) {
; CHECK-LABEL: @sink_operands_live_through_later_join(
; CHECK:       outer:
; CHECK-NEXT:    br i1 %c, label %then, label %merge
; CHECK:       merge:
; CHECK-NEXT:    %m = fmul float %x, %y
; CHECK-NEXT:    store float %m, ptr %p
;
entry:
  br i1 %d, label %outer, label %join

outer:
  %m = fmul float %x, %y
  br i1 %c, label %then, label %merge

then:
  store float 0.0, ptr %p
  br label %merge

merge:
  store float %m, ptr %p
  br label %join

join:
  %s = fadd float %x, %y
  ret float %s
}

; %x and %y are only used by PHIs on the edge from %then, which %merge cannot
; reach, so they are not live into %merge.
define float @no_sink_phi_use_not_reachable(float %x, float %y, i1 %c) {
; CHECK-LABEL: @no_sink_phi_use_not_reachable(
; CHECK-NEXT:  entry:
; AVOID-NEXT:    %m = fmul float %x, %y
; CHECK-NEXT:    br i1 %c, label %then, label %merge
; CHECK:       merge:
; CHECK-NEXT:    %px = phi float [ %x, %then ], [ 0.000000e+00, %entry ]
; CHECK-NEXT:    %py = phi float [ %y, %then ], [ 0.000000e+00, %entry ]
; DEFAULT-NEXT:  %m = fmul float %x, %y
;
entry:
  %m = fmul float %x, %y
  br i1 %c, label %then, label %merge

then:
  br label %merge

merge:
  %px = phi float [ %x, %then ], [ 0.0, %entry ]
  %py = phi float [ %y, %then ], [ 0.0, %entry ]
  %a = fadd float %px, %py
  %b = fadd float %a, %m
  ret float %b
}

; %x and %y are used by a PHI on an edge out of %merge, so they are live into
; %merge.
define float @sink_phi_use_reachable(float %x, float %y, i1 %c, i1 %d) {
; CHECK-LABEL: @sink_phi_use_reachable(
; CHECK-NEXT:  entry:
; CHECK-NEXT:    br i1 %c, label %then, label %merge
; CHECK:       merge:
; CHECK-NEXT:    %m = fmul float %x, %y
;
entry:
  %m = fmul float %x, %y
  br i1 %c, label %then, label %merge

then:
  br label %merge

merge:
  br i1 %d, label %left, label %join

left:
  br label %join

join:
  %px = phi float [ %x, %left ], [ %m, %merge ]
  %py = phi float [ %y, %left ], [ %m, %merge ]
  %a = fadd float %px, %py
  ret float %a
}

; In a loop, the uses of %x in the header come after its definition, so
; reaching them from %merge does not keep the old %x live.
define void @no_sink_use_after_redefinition(ptr %p, float %y, i1 %c) {
; CHECK-LABEL: @no_sink_use_after_redefinition(
; CHECK:       loop:
; CHECK-NEXT:    %x = load float, ptr %p
; CHECK-NEXT:    store float %x, ptr %p
; AVOID-NEXT:    %m = fmul float %x, %y
; CHECK-NEXT:    br i1 %c, label %then, label %merge
; CHECK:       merge:
; DEFAULT-NEXT:  %m = fmul float %x, %y
; CHECK-NEXT:    store volatile float %m, ptr %p
;
entry:
  br label %loop

loop:
  %x = load float, ptr %p
  store float %x, ptr %p
  %m = fmul float %x, %y
  br i1 %c, label %then, label %merge

then:
  store float 0.0, ptr %p
  br label %merge

merge:
  store volatile float %m, ptr %p
  br i1 %c, label %loop, label %exit

exit:
  ret void
}

; A load is only sunk into blocks with a single predecessor, so %v would first
; move into %node, which postdominates the entry. That keeps %p live instead of
; %v, so it is rejected.
define float @no_sink_load_through_postdominator(ptr %p, i1 %c, i1 %d) {
; CHECK-LABEL: @no_sink_load_through_postdominator(
; CHECK-NEXT:  entry:
; AVOID-NEXT:    %v = load float, ptr %p
; CHECK-NEXT:    br label %node
; CHECK:       use:
; DEFAULT-NEXT:  %v = load float, ptr %p
; CHECK-NEXT:    ret float %v
;
entry:
  %v = load float, ptr %p
  br label %node

node:
  br i1 %c, label %leaf, label %exit

leaf:
  br i1 %d, label %use, label %exit

use:
  ret float %v

exit:
  ret float 0.0
}

; %v could first move into the conditional block %a, but that would keep the
; 64-bit %p live instead of the 32-bit %v, so it stays in the entry.
define float @no_sink_load_wider_address(ptr %p, i1 %b, i1 %c, i1 %d) {
; CHECK-LABEL: @no_sink_load_wider_address(
; CHECK-NEXT:  entry:
; AVOID-NEXT:    %v = load float, ptr %p
; CHECK-NEXT:    br i1 %b, label %a, label %exit
; CHECK:       a:
; CHECK-NEXT:    br label %node
; CHECK:       use:
; DEFAULT-NEXT:  %v = load float, ptr %p
; CHECK-NEXT:    ret float %v
;
entry:
  %v = load float, ptr %p
  br i1 %b, label %a, label %exit

a:
  br label %node

node:
  br i1 %c, label %leaf, label %exit

leaf:
  br i1 %d, label %use, label %exit

use:
  ret float %v

exit:
  ret float 0.0
}

; %a, %b and %m only feed each other and the merge block, and their only input
; is %x. Moving them together keeps %x live instead of %m, which costs nothing,
; even though moving %m on its own would keep two values live instead of one.
define float @sink_group_into_postdominator(float %x, i1 %c, ptr %p) {
; CHECK-LABEL: @sink_group_into_postdominator(
; CHECK-NEXT:  entry:
; CHECK-NEXT:    br i1 %c, label %then, label %merge
; CHECK:       merge:
; CHECK-NEXT:    %a = fmul float %x, %x
; CHECK-NEXT:    %b = fadd float %a, 1.000000e+00
; CHECK-NEXT:    %m = fmul float %a, %b
; CHECK-NEXT:    ret float %m
;
entry:
  %a = fmul float %x, %x
  %b = fadd float %a, 1.0
  %m = fmul float %a, %b
  br i1 %c, label %then, label %merge

then:
  store float 0.0, ptr %p
  br label %merge

merge:
  ret float %m
}

; A chain of selects that picks one of several values for a conditional store.
; Sinking the chain into %store would keep all of its inputs live across the
; branch instead of one result.
define void @no_sink_select_chain_into_conditional_block(
    float %v0, float %v1, float %v2, float %v3, i1 %c0, i1 %c1, i1 %c2,
    i1 %c, ptr %p) {
; CHECK-LABEL: @no_sink_select_chain_into_conditional_block(
; CHECK-NEXT:  entry:
; AVOID-NEXT:    %s0 = select i1 %c0, float %v0, float %v1
; AVOID-NEXT:    %s1 = select i1 %c1, float %s0, float %v2
; AVOID-NEXT:    %s2 = select i1 %c2, float %s1, float %v3
; CHECK-NEXT:    br i1 %c, label %store, label %exit
; CHECK:       store:
; DEFAULT-NEXT:  %s0 = select i1 %c0, float %v0, float %v1
; DEFAULT-NEXT:  %s1 = select i1 %c1, float %s0, float %v2
; DEFAULT-NEXT:  %s2 = select i1 %c2, float %s1, float %v3
; CHECK-NEXT:    store float %s2, ptr %p
;
entry:
  %s0 = select i1 %c0, float %v0, float %v1
  %s1 = select i1 %c1, float %s0, float %v2
  %s2 = select i1 %c2, float %s1, float %v3
  br i1 %c, label %store, label %exit

store:
  store float %s2, ptr %p
  br label %exit

exit:
  ret void
}

; %a and %m, and the select chain, all sink to %store but share no values, so
; they are decided separately: %a and %m keep %x live instead of %m, while the
; chain would keep all of its inputs live.
define void @sink_unrelated_groups_separately(
    float %x, float %v0, float %v1, float %v2, i1 %c0, i1 %c1, i1 %c,
    ptr %p, ptr %q) {
; CHECK-LABEL: @sink_unrelated_groups_separately(
; CHECK-NEXT:  entry:
; AVOID-NEXT:    %s0 = select i1 %c0, float %v0, float %v1
; AVOID-NEXT:    %s1 = select i1 %c1, float %s0, float %v2
; CHECK-NEXT:    br i1 %c, label %store, label %exit
; CHECK:       store:
; CHECK-NEXT:    %a = fmul float %x, %x
; DEFAULT-NEXT:  %s0 = select i1 %c0, float %v0, float %v1
; DEFAULT-NEXT:  %s1 = select i1 %c1, float %s0, float %v2
; CHECK-NEXT:    %m = fmul float %a, %a
; CHECK-NEXT:    store float %s1, ptr %p
; CHECK-NEXT:    store float %m, ptr %q
;
entry:
  %a = fmul float %x, %x
  %s0 = select i1 %c0, float %v0, float %v1
  %s1 = select i1 %c1, float %s0, float %v2
  %m = fmul float %a, %a
  br i1 %c, label %store, label %exit

store:
  store float %s1, ptr %p
  store float %m, ptr %q
  br label %exit

exit:
  ret void
}

; Each extract on its own keeps all of %v live to free one element, but the
; extracts read the same value, so they are decided together: moving all of
; them keeps %v live instead of its elements.
define float @sink_sibling_extracts(ptr %p, i1 %c) {
; CHECK-LABEL: @sink_sibling_extracts(
; CHECK-NEXT:  entry:
; CHECK-NEXT:    %v = load <2 x float>, ptr %p
; CHECK-NEXT:    br i1 %c, label %then, label %merge
; CHECK:       merge:
; CHECK-NEXT:    %e0 = extractelement <2 x float> %v, i64 0
; CHECK-NEXT:    %e1 = extractelement <2 x float> %v, i64 1
; CHECK-NEXT:    %s = fadd float %e0, %e1
;
entry:
  %v = load <2 x float>, ptr %p
  %e0 = extractelement <2 x float> %v, i64 0
  %e1 = extractelement <2 x float> %v, i64 1
  br i1 %c, label %then, label %merge

then:
  store float 0.0, ptr %p
  br label %merge

merge:
  %s = fadd float %e0, %e1
  ret float %s
}

; %m is only used on the back edge, by the PHI in %header, so it sinks to
; %latch, where %acc and %x are live anyway.
define void @sink_phi_use_in_same_block(float %x, i1 %c, i1 %d, ptr %p) {
; CHECK-LABEL: @sink_phi_use_in_same_block(
; CHECK:       header:
; CHECK-NEXT:    %acc = phi float [ 0.000000e+00, %entry ], [ %m, %latch ]
; CHECK-NEXT:    br i1 %c, label %then, label %latch
; CHECK:       latch:
; CHECK-NEXT:    %m = fmul float %acc, %x
;
entry:
  br label %header

header:
  %acc = phi float [ 0.0, %entry ], [ %m, %latch ]
  %m = fmul float %acc, %x
  br i1 %c, label %then, label %latch

then:
  store float 0.0, ptr %p
  br label %latch

latch:
  store float %acc, ptr %p
  store float %x, ptr %p
  br i1 %d, label %header, label %exit

exit:
  ret void
}

; %e would sink to %deep, assuming that %x sinks to %mid. But %x stays, since
; sinking it keeps %a and %b live instead. %e then stays too: sinking it would
; keep all of %x live down to %deep to free one element.
define float @no_sink_user_of_input_that_stays(<4 x float> %a, <4 x float> %b,
                                               i1 %c, i1 %d, ptr %p) {
; CHECK-LABEL: @no_sink_user_of_input_that_stays(
; CHECK-NEXT:  entry:
; AVOID-NEXT:    %x = fadd <4 x float> %a, %b
; AVOID-NEXT:    %e = extractelement <4 x float> %x, i32 0
; CHECK-NEXT:    br i1 %c, label %then, label %mid
;
entry:
  %x = fadd <4 x float> %a, %b
  %e = extractelement <4 x float> %x, i32 0
  br i1 %c, label %then, label %mid

then:
  store float 0.0, ptr %p
  br label %mid

mid:
  store <4 x float> %x, ptr %p
  br i1 %d, label %deep, label %exit

deep:
  ret float %e

exit:
  ret float 0.0
}
