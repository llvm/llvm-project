; RUN: opt -passes='verify<regions>,print<regions>' -verify-region-info -disable-output %s 2>&1 | FileCheck %s

; Only one block: no regions besides the top-level one.
define void @single_block() {
entry:
  ret void
}
; CHECK-LABEL: Region Tree for function: single_block
; CHECK:      [0] entry => <Function Return>
; CHECK-NEXT: End region tree

; Irreducible cycle between %b and %c. %c dominates %exit and %exit
; post-dominates %c, but %b is reachable directly from %entry, so the edge
; %c -> %b leaves %c's dominator subtree without going through %exit.
define void @two_entries(i1 %first, i1 %again) {
entry:
  br i1 %first, label %b, label %c
b:
  br label %c
c:
  br i1 %again, label %b, label %exit
exit:
  ret void
}
; CHECK-LABEL: Region Tree for function: two_entries
; CHECK:      [0] entry => <Function Return>
; CHECK-NEXT:   [1] entry => exit
; CHECK-NEXT: End region tree

; The first diamond ends at %middle, where the second one starts. The
; self-loop at %left and both switch cases to %right preserve that boundary.
define void @consecutive_regions(i32 %x, i1 %again) {
entry:
  switch i32 %x, label %left [i32 0, label %right
                              i32 1, label %right]
left:
  br i1 %again, label %left, label %middle
right:
  br label %middle
middle:
  br i1 %again, label %a, label %b
a:
  br label %exit
b:
  br label %exit
exit:
  ret void
}
; CHECK-LABEL: Region Tree for function: consecutive_regions
; CHECK:      [0] entry => <Function Return>
; CHECK-NEXT:   [1] entry => middle
; CHECK-NEXT:     [2] left => middle
; CHECK-NEXT:   [1] middle => exit
; CHECK-NEXT: End region tree

; Try %one as the entry and %two as the exit. The edge from %one back to
; %header leaves through a second block. The same problem occurs at %two
; and %three, so all three nested regions start at %header.
define void @failed_candidates(i1 %again) {
entry:
  br label %header
header:
  br label %one
one:
  br i1 %again, label %header, label %two
two:
  br i1 %again, label %header, label %three
three:
  br i1 %again, label %header, label %done
done:
  ret void
}
; CHECK-LABEL: Region Tree for function: failed_candidates
; CHECK:      [0] entry => <Function Return>
; CHECK-NEXT:   [1] header => done
; CHECK-NEXT:     [2] header => three
; CHECK-NEXT:       [3] header => two
; CHECK-NEXT: End region tree

; The backedge %b -> %side enters (%a, %b) at %side, which is not the entry,
; so (%a, %b) is not a region. (%b, %c) is not one either, because that edge
; leaves %b. Once %c is the exit, %b and %side are both inside (%a, %c), so
; (%a, %c) is a region.
define void @side_backedge_recovers(i1 %cond, i1 %again) {
entry:
  br label %a
a:
  br i1 %cond, label %side, label %b
side:
  br label %b
b:
  br i1 %again, label %side, label %c
c:
  ret void
}
; CHECK-LABEL: Region Tree for function: side_backedge_recovers
; CHECK:      [0] entry => <Function Return>
; CHECK-NEXT:   [1] a => c
; CHECK-NEXT: End region tree

; The backedge %c -> %b enters (%a, %c) at %b, which is not the entry, so
; (%a, %c) is not a region. Once %d is the exit, %c is inside (%a, %d), so
; (%a, %d) is a region. (%a, %b) is also a region.
define void @chain_backedge_blocks_outer(i1 %c1, i1 %c2, i1 %again) {
entry:
  br label %a
a:
  br i1 %c1, label %a1, label %b
a1:
  br label %b
b:
  br i1 %c2, label %a, label %c
c:
  br i1 %again, label %b, label %d
d:
  ret void
}
; CHECK-LABEL: Region Tree for function: chain_backedge_blocks_outer
; CHECK:      [0] entry => <Function Return>
; CHECK-NEXT:   [1] a => d
; CHECK-NEXT:     [2] a => b
; CHECK-NEXT: End region tree

; The immediate post-dominator of %b is the loop header %outer, which %a does
; not dominate. The backedge %b -> %a rules out (%b, %outer), so the region
; ending at %outer starts at %a, and it shares that entry with (%a, %b).
define void @off_subtree_exit_above_tail(i1 %c1, i1 %c2, i1 %c3, i1 %again) {
entry:
  br label %outer
outer:
  br i1 %c1, label %head, label %done
head:
  br i1 %c2, label %h1, label %a
h1:
  br label %a
a:
  br i1 %c3, label %a1, label %b
a1:
  br label %b
b:
  br i1 %again, label %a, label %outer
done:
  ret void
}
; CHECK-LABEL: Region Tree for function: off_subtree_exit_above_tail
; CHECK:      [0] entry => <Function Return>
; CHECK-NEXT:   [1] outer => done
; CHECK-NEXT:     [2] head => a
; CHECK-NEXT:     [2] a => outer
; CHECK-NEXT:       [3] a => b
; CHECK-NEXT: End region tree

; The exit of %a is the loop header %h, which %a does not dominate. Edges from
; %a and %b to %h are allowed, but %b -> %s1 also leaves %a's dominator subtree
; to a sibling visited before %a, so (%a, %h) is not a region.
define void @off_subtree_exit_second_target_before(i32 %x, i1 %c) {
entry:
  br label %h
h:
  switch i32 %x, label %done [i32 0, label %s1
                              i32 1, label %a
                              i32 2, label %s2]
s1:
  br label %h
a:
  br i1 %c, label %b, label %h
b:
  br i1 %c, label %h, label %s1
s2:
  br label %h
done:
  ret void
}
; CHECK-LABEL: Region Tree for function: off_subtree_exit_second_target_before
; CHECK:      [0] entry => <Function Return>
; CHECK-NEXT:   [1] h => done
; CHECK-NEXT: End region tree

; Same as above, but the extra edge %a -> %s goes to a sibling visited after
; %a and before the exit %j, so (%a, %j) is not a region.
define void @off_subtree_exit_second_target_after(i32 %x, i1 %c) {
entry:
  br label %h
h:
  switch i32 %x, label %done [i32 0, label %a
                              i32 1, label %s
                              i32 2, label %j]
a:
  br i1 %c, label %s, label %b
b:
  br label %j
s:
  br label %j
j:
  br label %h
done:
  ret void
}
; CHECK-LABEL: Region Tree for function: off_subtree_exit_second_target_after
; CHECK:      [0] entry => <Function Return>
; CHECK-NEXT:   [1] h => done
; CHECK-NEXT: End region tree

; Without an extra edge, (%a, %h) is a region.
define void @off_subtree_exit_only(i32 %x, i1 %c) {
entry:
  br label %h
h:
  switch i32 %x, label %done [i32 0, label %s1
                              i32 1, label %a
                              i32 2, label %s2]
s1:
  br label %h
a:
  br i1 %c, label %b, label %h
b:
  br label %h
s2:
  br label %h
done:
  ret void
}
; CHECK-LABEL: Region Tree for function: off_subtree_exit_only
; CHECK:      [0] entry => <Function Return>
; CHECK-NEXT:   [1] h => done
; CHECK-NEXT:     [2] a => h
; CHECK-NEXT: End region tree
