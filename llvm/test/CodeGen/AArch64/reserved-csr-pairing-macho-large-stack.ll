; RUN: llc -mtriple=arm64-apple-macos -mattr=+reserve-x21 \
; RUN:   -verify-machineinstrs < %s | FileCheck %s \
; RUN:   --implicit-check-not=x21 --implicit-check-not=w21

; The large frame triggers scratch-register selection after the initial
; callee-save pairing loop. Clobber X23-X28 so that X22 is the last unspilled
; GPR candidate. Its partner X21 is user-reserved and must not be added when
; selecting a scratch register. Another candidate or an emergency spill slot
; is allowed; do not require a particular scratch register or frame layout.
define void @large_stack() nounwind uwtable(sync) {
; CHECK-LABEL: _large_stack:
; CHECK:         stp x28, x27,
; CHECK:         stp x26, x25,
; CHECK:         stp x24, x23,
; CHECK:         ldp x24, x23,
; CHECK:         ldp x26, x25,
; CHECK:         ldp x28, x27,
; CHECK:         ret
  %buffer = alloca [4096 x i8], align 16
  call void asm sideeffect "", "r,~{x23},~{x24},~{x25},~{x26},~{x27},~{x28}"(ptr %buffer)
  ret void
}
