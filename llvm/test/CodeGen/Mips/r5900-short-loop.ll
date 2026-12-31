; RUN: llc -mtriple=mips64el -mcpu=r5900 < %s | FileCheck %s -check-prefix=FIX
; RUN: llc -mtriple=mips64el -mcpu=r5900 -mattr=-fix-r5900 < %s | FileCheck %s -check-prefix=NOFIX
; RUN: llc -mtriple=mipsel -mcpu=r5900 < %s | FileCheck %s -check-prefix=FIX32
; RUN: llc -mtriple=mipsel -mcpu=r5900 -disable-mips-df-succbb-search=false \
; RUN:   < %s | FileCheck %s -check-prefix=SUCC
;
; Test R5900 short loop erratum fix.
; The R5900 has a hardware bug where short loops (6 instructions or fewer)
; with a branch may exit after 1-2 iterations instead of the expected count.
; The fix ensures the delay slot contains a NOP for such short backward branches.

; Short loop test with store - delay slot can be filled when fix is disabled
; With fix enabled: bnez followed by nop
; With fix disabled: bnez followed by daddiu (delay slot filled)

; FIX-LABEL: test_short_loop_store:
; FIX:       .LBB0_1:
; FIX:       bnez
; FIX-NEXT:  nop

; NOFIX-LABEL: test_short_loop_store:
; NOFIX:     .LBB0_1:
; NOFIX:     bnez
; NOFIX-NEXT: daddiu
define void @test_short_loop_store(ptr %arr, i32 %n) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %ptr = getelementptr i32, ptr %arr, i32 %i
  store i32 %i, ptr %ptr
  %inc = add i32 %i, 1
  %cmp = icmp slt i32 %inc, %n
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

; Long loop - should NOT be affected by the fix (too many instructions)
; Delay slot can be filled since loop is longer than 6 instructions
; The scheduler may choose different instructions for the delay slot
; FIX-LABEL: test_long_loop:
; FIX:       .LBB1_1:
; FIX:       bnez ${{[0-9]+}}, .LBB1_1
; Delay slot should be filled with actual instruction, not nop
; FIX-NEXT:  {{sw|daddiu|addu}}

; NOFIX-LABEL: test_long_loop:
; NOFIX:     .LBB1_1:
; NOFIX:     bnez ${{[0-9]+}}, .LBB1_1
; NOFIX-NEXT: {{sw|daddiu|addu}}
define i32 @test_long_loop(ptr %arr, i32 %n) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %sum = phi i32 [ 0, %entry ], [ %add, %loop ]
  %ptr = getelementptr i32, ptr %arr, i32 %i
  %val = load i32, ptr %ptr
  %mul = mul i32 %val, %i
  %add = add i32 %sum, %mul
  %ptr2 = getelementptr i32, ptr %arr, i32 %add
  store i32 %add, ptr %ptr2
  %inc = add i32 %i, 1
  %cmp = icmp slt i32 %inc, %n
  br i1 %cmp, label %loop, label %exit

exit:
  ret i32 %add
}

; An empty inline asm emits no instructions, so this loop is still short.
; FIX32-LABEL: test_short_loop_empty_asm:
; FIX32:       {{[$.]}}BB{{[0-9]+}}_1:
; FIX32:       bnez
; FIX32-NEXT:  nop
define void @test_short_loop_empty_asm(ptr %p, i32 %n, i32 %k) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %q = phi ptr [ %p, %entry ], [ %q1, %loop ]
  %v = load volatile i32, ptr %q
  %w = add i32 %v, %k
  store volatile i32 %w, ptr %q
  call void asm sideeffect "", ""()
  %q1 = getelementptr i32, ptr %q, i32 1
  %inc = add i32 %i, 1
  %cmp = icmp ne i32 %inc, %n
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

; Labels, directives and comments in inline asm emit no instructions either.
; FIX32-LABEL: test_short_loop_asm_no_insns:
; FIX32:       {{[$.]}}BB{{[0-9]+}}_1:
; FIX32:       bnez
; FIX32-NEXT:  nop
define void @test_short_loop_asm_no_insns(ptr %p, i32 %n, i32 %k) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %q = phi ptr [ %p, %entry ], [ %q1, %loop ]
  %v = load volatile i32, ptr %q
  %w = add i32 %v, %k
  store volatile i32 %w, ptr %q
  call void asm sideeffect "1:\0A\09.set push # c\0A\09.set pop; x = 1", ""()
  %q1 = getelementptr i32, ptr %q, i32 1
  %inc = add i32 %i, 1
  %cmp = icmp ne i32 %inc, %n
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

; Two instructions in inline asm make the loop long enough to fill the delay
; slot.
; FIX32-LABEL: test_long_loop_asm:
; FIX32:       {{[$.]}}BB{{[0-9]+}}_1:
; FIX32:       bnez
; FIX32-NEXT:  addiu
define void @test_long_loop_asm(ptr %p, i32 %n, i32 %k) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %q = phi ptr [ %p, %entry ], [ %q1, %loop ]
  %v = load volatile i32, ptr %q
  %w = add i32 %v, %k
  store volatile i32 %w, ptr %q
  call void asm sideeffect "1: sync\0A\09sync", ""()
  %q1 = getelementptr i32, ptr %q, i32 1
  %inc = add i32 %i, 1
  %cmp = icmp ne i32 %inc, %n
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

; The loop is rotated, so it is two blocks that fall through into each other
; with one branch at the end. It is still a short loop.
; FIX32-LABEL: test_short_loop_two_blocks:
; FIX32:       # %body
; FIX32:       addiu
; FIX32:       # %head
; FIX32:       bne
; FIX32-NEXT:  nop
define void @test_short_loop_two_blocks(ptr %p, ptr noalias %q, i32 %n,
                                        i32 %k, i32 %flag) {
entry:
  %c0 = icmp eq i32 %flag, 0
  br i1 %c0, label %exit, label %head, !prof !1

head:
  %pp = phi ptr [ %p, %entry ], [ %pn, %body ]
  %v = load volatile i32, ptr %pp
  %x = xor i32 %v, %k
  store volatile i32 %x, ptr %q
  %c = icmp eq i32 %x, %n
  br i1 %c, label %exit, label %body, !prof !0

body:
  %pn = getelementptr i8, ptr %pp, i32 4
  br label %head

exit:
  ret void
}

; Six instructions over the two blocks make the loop long enough to fill the
; delay slot.
; FIX32-LABEL: test_long_loop_two_blocks:
; FIX32:       # %head
; FIX32:       bne
; FIX32-NEXT:  sw
define void @test_long_loop_two_blocks(ptr %p, ptr noalias %q, i32 %n,
                                       i32 %k, i32 %flag) {
entry:
  %c0 = icmp eq i32 %flag, 0
  br i1 %c0, label %exit, label %head, !prof !1

head:
  %pp = phi ptr [ %p, %entry ], [ %pn, %body ]
  %v = load volatile i32, ptr %pp
  %x = xor i32 %v, %k
  %q1 = getelementptr i8, ptr %q, i32 4
  %q2 = getelementptr i8, ptr %q, i32 8
  store volatile i32 %x, ptr %q2
  store volatile i32 %x, ptr %q1
  store volatile i32 %x, ptr %q
  %c = icmp eq i32 %x, %n
  br i1 %c, label %exit, label %body, !prof !0

body:
  %pn = getelementptr i8, ptr %pp, i32 4
  br label %head

exit:
  ret void
}

; Filling the delay slot of the guard from the loop would also put a copy in
; the delay slot of the loop branch.
; SUCC-LABEL: test_short_loop_succ_search:
; SUCC:       beqz
; SUCC-NEXT:  nop
; SUCC:       # %loop
; SUCC:       bne
; SUCC-NEXT:  nop
define void @test_short_loop_succ_search(ptr %p, i32 %x, i32 %n, i32 %flag) {
entry:
  %c = icmp eq i32 %flag, 0
  br i1 %c, label %exit, label %loop, !prof !0

loop:
  %x1 = phi i32 [ %x, %entry ], [ %x2, %loop ]
  %x2 = xor i32 %x1, 1234
  store volatile i32 %x2, ptr %p
  %d = icmp ne i32 %x2, %n
  br i1 %d, label %loop, label %exit, !prof !1

exit:
  ret void
}

!0 = !{!"branch_weights", i32 1, i32 1000}
!1 = !{!"branch_weights", i32 1000, i32 1}
