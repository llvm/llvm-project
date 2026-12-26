; RUN: not llc -mtriple=x86_64-unknown-linux -filetype=null < %s 2>&1 \
; RUN:   | FileCheck --implicit-check-not=error: %s

; An indirect input whose constraint is neither a register nor a memory one is
; treated as memory, as 'X' is, but only if the target has a memory constraint
; ID for it. X86 has none for these, so they're errors, not crashes.

; '>' is a memory operand with autoincrement, which X86 doesn't have. Clang
; emits this for: asm volatile("" : : ">"(x));
; CHECK: error: invalid operand for inline asm constraint '>'
define void @autoinc(ptr %p) {
  call void asm sideeffect "", "*>"(ptr elementtype(i32) %p)
  ret void
}

; '<' is a memory operand with autodecrement.
; CHECK: error: invalid operand for inline asm constraint '<'
define void @autodec(ptr %p) {
  call void asm sideeffect "", "*<"(ptr elementtype(i32) %p)
  ret void
}

; The same for a target constraint that takes an immediate.
; CHECK: error: invalid operand for inline asm constraint 'e'
define void @imm_e(ptr %p) {
  call void asm sideeffect "", "*e"(ptr elementtype(i32) %p)
  ret void
}
