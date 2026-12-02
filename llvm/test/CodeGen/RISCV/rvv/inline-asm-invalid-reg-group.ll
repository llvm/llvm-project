; RUN: not llc -mtriple=riscv64 -mattr=+v < %s 2>&1 | FileCheck %s

; v1 isn't a valid start register for an LMUL=2 register group.
; CHECK: error: could not allocate input reg for constraint '{v1}'
define void @misaligned_lmul2(<vscale x 4 x i32> %v) nounwind {
  call void asm sideeffect "# $0", "{v1}"(<vscale x 4 x i32> %v)
  ret void
}
