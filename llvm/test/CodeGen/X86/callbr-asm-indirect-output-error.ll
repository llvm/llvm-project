; RUN: not llc -mtriple=x86_64-linux-gnu < %s 2>&1 | FileCheck %s

; INLINEASM_BR is a terminator, so a callbr's indirect output can't be stored
; after the asm. InlineAsmPrepare makes "=*r" and "=*{reg}" outputs direct.
; Other register constraints, like x86's "q", still reach ISel indirect, and
; are diagnosed whether or not the callbr has indirect destinations.

; CHECK: error: callbr cannot store indirect output for constraint 'q'
define void @test_indirect_q_output(ptr %p) {
entry:
  callbr void asm "", "=*q,!i"(ptr elementtype(i32) %p)
          to label %a [label %b]
a:
  ret void
b:
  ret void
}

; CHECK: error: callbr cannot store indirect output for constraint 'q'
define void @test_indirect_q_output_no_indirect_dests(ptr %p) {
entry:
  callbr void asm "", "=*q"(ptr elementtype(i32) %p) to label %a []
a:
  ret void
}
