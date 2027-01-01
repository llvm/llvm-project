; RUN: not llc -mtriple=x86_64-linux-gnu < %s 2>&1 | FileCheck %s

; ISel emits nothing after an INLINEASM_BR, so a callbr's indirect output can't
; be stored after the asm. InlineAsmPrepare makes an indirect output that ISel
; puts in a register direct, but only if each alternative of its constraint only
; allows a register, since ISel may pick another alternative once the output is
; direct. Here ISel picks the first alternative, where the tie rules out memory,
; so the output still reaches ISel indirect, in an "r" register. It's diagnosed
; whether or not the callbr has indirect destinations.

; CHECK: error: callbr cannot store indirect output for constraint 'r'
define void @test_indirect_alternatives_output(ptr %p, i32 %x) {
entry:
  callbr void asm "", "=*rm|r,0|0,!i"(ptr elementtype(i32) %p, i32 %x)
          to label %a [label %b]
a:
  ret void
b:
  ret void
}

; CHECK: error: callbr cannot store indirect output for constraint 'r'
define void @test_indirect_alternatives_output_no_indirect_dests(ptr %p, i32 %x) {
entry:
  callbr void asm "", "=*rm|r,0|0"(ptr elementtype(i32) %p, i32 %x)
          to label %a []
a:
  ret void
}
