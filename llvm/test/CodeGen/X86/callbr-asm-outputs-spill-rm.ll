; RUN: llc -mtriple=x86_64-- -regalloc=greedy -verify-machineinstrs < %s | FileCheck %s

; A direct "=rm" callbr output under register pressure. See
; callbr-asm-outputs-spill.ll for the "=r" case.
;
; Direct "=rm" outputs need the "rm" stack (#214061). Without it, ISel asserts
; "Can only indirectify direct input operands!", so add this test only once
; that stack has landed.
;
; The checks are hand-written so that they state the invariant.

; With "=rm", the register allocator can fold the output into the asm under the
; same pressure: the asm writes the stack slot, and there's no store at all.
define i32 @test_fold_rm_output() {
; CHECK-LABEL: test_fold_rm_output:
; CHECK:       #APP
; CHECK-NEXT:  movl $1, {{-?[0-9]+}}(%rsp)
; CHECK-NEXT:  #NO_APP
; CHECK-NOT:   Spill
; CHECK:       .Lfunc_end0:
entry:
  %r = callbr i32 asm "movl $$1, $0", "=rm,!i"() to label %a [label %b]
a:
  call void asm sideeffect "# clobber a", "~{rax},~{rbx},~{rcx},~{rdx},~{rsi},~{rdi},~{rbp},~{r8},~{r9},~{r10},~{r11},~{r12},~{r13},~{r14},~{r15}"()
  ret i32 %r
b:
  call void asm sideeffect "# clobber b", "~{rax},~{rbx},~{rcx},~{rdx},~{rsi},~{rdi},~{rbp},~{r8},~{r9},~{r10},~{r11},~{r12},~{r13},~{r14},~{r15}"()
  %r2 = add i32 %r, 1
  ret i32 %r2
}
