; RUN: llc -mtriple=x86_64-- -regalloc=fast -fast-isel=false -verify-machineinstrs < %s | FileCheck %s

; RegAllocFast spills a register that's live out of its block right after the
; def. An INLINEASM_BR is a terminator, so its output is spilled at the top of
; each successor instead, and nothing but a branch follows the asm.
;
; The checks are hand-written so that they state the invariant. Regenerate them
; with update_llc_test_checks.py once they pass.

declare void @use(i32)
declare void @other(i32)

define void @test_output_live_into_both() {
; CHECK-LABEL: test_output_live_into_both:
; CHECK:       #APP
; CHECK:       #NO_APP
; CHECK-NEXT:  {{(\.LBB0_[0-9]+:|# %bb\.[0-9]+:|[[:space:]]+jmp[[:space:]])}}
; CHECK:       # %a
; CHECK-NOT:   {{^[[:space:]]+[a-z]}}
; CHECK:       movl %eax, {{[0-9]+}}(%rsp) # 4-byte Spill
; CHECK:       callq use
; CHECK:       # Label of block must be emitted
; CHECK-NOT:   {{^[[:space:]]+[a-z]}}
; CHECK:       movl %eax, {{[0-9]+}}(%rsp) # 4-byte Spill
; CHECK:       callq other
entry:
  %r = callbr i32 asm "mov $$1, $0", "=r,!i"() to label %a [label %b]
a:
  call void @use(i32 %r)
  ret void
b:
  call void @other(i32 %r)
  ret void
}
