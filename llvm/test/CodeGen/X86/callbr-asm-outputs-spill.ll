; RUN: llc -mtriple=x86_64-- -regalloc=greedy -verify-machineinstrs < %s | FileCheck %s

; An INLINEASM_BR is a terminator, so a spill of its output can't follow it.
; The spill goes at the top of each successor where the output is live in, and
; each successor reloads from the slot its own store wrote.
;
; The checks are hand-written so that they state the invariant. Regenerate them
; with update_llc_test_checks.py once they pass.

; Both successors clobber every GPR, so the output has to be spilled on both
; paths. This is the RFC's example.
define i32 @test_spill_output_live_into_both() {
; CHECK-LABEL: test_spill_output_live_into_both:
; CHECK:       #APP
; CHECK-NEXT:  movl $1, %[[R:[a-z0-9]+]]
; CHECK-NEXT:  #NO_APP
; CHECK-NOT:   Spill
; CHECK:       # %a
; CHECK-NOT:   {{^[[:space:]]+[a-z]}}
; CHECK:       movl %[[R]], [[SLOTA:-?[0-9]+]](%rsp) # 4-byte Spill
; CHECK-NEXT:  #APP
; CHECK-NEXT:  # clobber a
; CHECK-NEXT:  #NO_APP
; CHECK-NEXT:  movl [[SLOTA]](%rsp), %eax # 4-byte Reload
; CHECK:       # Label of block must be emitted
; CHECK-NOT:   {{^[[:space:]]+[a-z]}}
; CHECK:       movl %[[R]], [[SLOTB:-?[0-9]+]](%rsp) # 4-byte Spill
; CHECK-NEXT:  #APP
; CHECK-NEXT:  # clobber b
; CHECK-NEXT:  #NO_APP
; CHECK-NEXT:  movl [[SLOTB]](%rsp), %e{{[a-z0-9]+}} # 4-byte Reload
entry:
  %r = callbr i32 asm "mov $$1, $0", "=r,!i"() to label %a [label %b]
a:
  call void asm sideeffect "# clobber a", "~{rax},~{rbx},~{rcx},~{rdx},~{rsi},~{rdi},~{rbp},~{r8},~{r9},~{r10},~{r11},~{r12},~{r13},~{r14},~{r15}"()
  ret i32 %r
b:
  call void asm sideeffect "# clobber b", "~{rax},~{rbx},~{rcx},~{rdx},~{rsi},~{rdi},~{rbp},~{r8},~{r9},~{r10},~{r11},~{r12},~{r13},~{r14},~{r15}"()
  %r2 = add i32 %r, 1
  ret i32 %r2
}
