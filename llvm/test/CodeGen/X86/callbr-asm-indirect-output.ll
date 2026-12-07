; RUN: llc -mtriple=x86_64-linux-gnu < %s | FileCheck %s

; An indirect output with a register constraint used to be stored after the
; asm, where a callbr's asm could already have branched to an indirect target.
; InlineAsmPrepare now makes it a direct output and stores it at the top of each
; successor, so both paths see the asm's value.
;
; The successors return different values so that branch folding can't merge
; them into one block with one store. The checks are hand-written so that they
; don't depend on which registers the outputs get.

; CHECK-LABEL: indirect_reg_output:
; CHECK:       #APP
; CHECK:       #NO_APP
; CHECK-NOT:   retq
; CHECK:       movl %{{[a-z0-9]+}}, (%rdi)
; CHECK:       retq
; CHECK:       # Label of block must be emitted
; CHECK-NOT:   retq
; CHECK:       movl %{{[a-z0-9]+}}, (%rdi)
; CHECK:       retq
; CHECK-LABEL: .Lfunc_end0:
define i32 @indirect_reg_output(ptr %p) {
entry:
  callbr void asm "", "=*r,!i"(ptr elementtype(i32) %p)
          to label %a [label %b]
a:
  ret i32 0
b:
  ret i32 1
}

; CHECK-LABEL: indirect_reg_output_with_direct_output:
; CHECK:       #APP
; CHECK:       #NO_APP
; CHECK-NOT:   retq
; CHECK:       movl %{{[a-z0-9]+}}, (%rdi)
; CHECK:       retq
; CHECK:       # Label of block must be emitted
; CHECK-NOT:   retq
; CHECK:       movl %{{[a-z0-9]+}}, (%rdi)
; CHECK:       retq
; CHECK-LABEL: .Lfunc_end1:
define i32 @indirect_reg_output_with_direct_output(ptr %p) {
entry:
  %r = callbr i32 asm "", "=r,=*r,!i"(ptr elementtype(i32) %p)
          to label %a [label %b]
a:
  ret i32 %r
b:
  ret i32 0
}

; Without indirect targets, the store is on the only path.
; CHECK-LABEL: no_indirect_targets:
; CHECK:       #APP
; CHECK-NEXT:  #NO_APP
; CHECK-NOT:   retq
; CHECK:       movl %eax, (%rdi)
; CHECK-NEXT:  retq
define void @no_indirect_targets(ptr %p) {
entry:
  callbr void asm "", "=*r"(ptr elementtype(i32) %p)
          to label %a []
a:
  ret void
}

; The asm writes a memory output itself.
; CHECK-LABEL: indirect_mem_output:
; CHECK:       #APP
; CHECK-NEXT:  # (%rdi)
; CHECK-NEXT:  #NO_APP
define void @indirect_mem_output(ptr %p) {
entry:
  callbr void asm "# $0", "=*m,!i"(ptr elementtype(i32) %p)
          to label %a [label %b]
a:
  ret void
b:
  ret void
}
