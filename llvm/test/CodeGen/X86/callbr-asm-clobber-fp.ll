; RUN: llc -mtriple=x86_64-- -frame-pointer=all -fast-isel=false -regalloc=fast -verify-machineinstrs < %s | FileCheck %s

; An asm that clobbers the frame pointer has it saved before the asm and
; restored after. An asm goto can branch to its indirect target, so the restore
; goes at the top of each successor, not after the asm: there it would be
; skipped on the indirect path, and it can't follow a terminator anyway.
; (#233074)
;
; The checks are hand-written so that they state the invariant. Regenerate them
; with update_llc_test_checks.py once they pass.

declare void @use(ptr)
declare void @other(ptr)

define void @test_rbp_clobber_restored_on_both_paths() {
; CHECK-LABEL: test_rbp_clobber_restored_on_both_paths:
; CHECK:       pushq %rbp
; CHECK:       #APP
; CHECK:       #NO_APP
; CHECK-NEXT:  {{(\.LBB0_[0-9]+:|# %bb\.[0-9]+:|[[:space:]]+jmp[[:space:]])}}
; CHECK:       # %a
; CHECK-NOT:   leaq
; CHECK:       popq %rbp
; CHECK:       leaq -4(%rbp), %rdi
; CHECK:       callq use
; CHECK:       # Label of block must be emitted
; CHECK-NOT:   leaq
; CHECK:       popq %rbp
; CHECK:       leaq -4(%rbp), %rdi
; CHECK:       callq other
entry:
  %x = alloca i32, align 4
  callbr void asm sideeffect "xorl %ebp, %ebp; jmp ${0:l}", "!i,~{rbp},~{dirflag},~{fpsr},~{flags}"()
          to label %a [label %b]
a:
  call void @use(ptr %x)
  ret void
b:
  call void @other(ptr %x)
  ret void
}
