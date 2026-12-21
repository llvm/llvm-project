; RUN: not llc -mtriple=x86_64-unknown-linux-gnu -filetype=null < %s 2>&1 \
; RUN:   | FileCheck --implicit-check-not=error: %s

; An indirect input whose constraint is neither a register nor a memory one is
; treated as memory, as 'X' is, but only if the target has a memory constraint
; ID for it. X86 has none for these, so they're errors, not crashes.

; '>' is a memory operand with autoincrement, which X86 doesn't have. Clang
; emits this for: asm volatile("" : : ">"(x));
; CHECK: error: invalid operand for inline asm constraint '>' at line 1
define void @autoinc(ptr %p) {
  call void asm sideeffect "", "*>,~{dirflag},~{fpsr},~{flags}"(ptr elementtype(i32) %p), !srcloc !1
  ret void
}

; '<' is a memory operand with autodecrement.
; CHECK: error: invalid operand for inline asm constraint '<' at line 2
define void @autodec(ptr %p) {
  call void asm sideeffect "", "*<,~{dirflag},~{fpsr},~{flags}"(ptr elementtype(i32) %p), !srcloc !2
  ret void
}

; The same for a target constraint that takes an immediate.
; CHECK: error: invalid operand for inline asm constraint 'e' at line 3
define void @imm_e(ptr %p) {
  call void asm sideeffect "", "*e,~{dirflag},~{fpsr},~{flags}"(ptr elementtype(i32) %p), !srcloc !3
  ret void
}

!1 = !{i64 1}
!2 = !{i64 2}
!3 = !{i64 3}
