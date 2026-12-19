; MachO compact unwind can only describe GPR callee-saves stored in fixed pairs
; (x19/x20, x21/x22, ...). A register reserved with +reserve-xN (-ffixed-xN)
; must never be saved or restored, so when a register that has to be saved is
; paired with a reserved one, the function must save it on its own and fall
; back to DWARF unwind info instead of pulling the reserved register in.

; RUN: llc -mtriple=arm64-apple-macos -mattr=+reserve-x21 \
; RUN:   -verify-machineinstrs < %s | FileCheck %s --check-prefix=X21 \
; RUN:   --implicit-check-not=x21 --implicit-check-not=w21
; RUN: llc -mtriple=arm64-apple-macos -mattr=+reserve-x20 \
; RUN:   -verify-machineinstrs < %s | FileCheck %s --check-prefix=X20 \
; RUN:   --implicit-check-not=x20 --implicit-check-not=w20
; RUN: llc -mtriple=arm64-apple-macos -mattr=+reserve-x21 -filetype=obj \
; RUN:   < %s -o %t.x21.o
; RUN: llvm-objdump --unwind-info %t.x21.o | FileCheck %s --check-prefix=UNWIND

; X22 must be saved, but its compact unwind partner X21 is reserved: save X22
; alone and keep X21 out of the spills, reloads and CFI.
define void @clobber_x22() nounwind uwtable(sync) {
; X21-LABEL: _clobber_x22:
; X21:         str x22, [sp, #-16]!
; X21-NEXT:    .cfi_def_cfa_offset 16
; X21-NEXT:    .cfi_offset w22, -16
; X21:         ldr x22, [sp], #16
; X21:         ret
  call void asm sideeffect "", "~{x22}"()
  ret void
}

; X19 must be saved, but its compact unwind partner X20 is reserved. This used
; to trip the "Odd number of callee-saved regs to spill!" assertion.
define void @clobber_x19() nounwind uwtable(sync) {
; X20-LABEL: _clobber_x19:
; X20:         str x19, [sp, #-16]!
; X20-NEXT:    .cfi_def_cfa_offset 16
; X20-NEXT:    .cfi_offset w19, -16
; X20:         ldr x19, [sp], #16
; X20:         ret
  call void asm sideeffect "", "~{x19}"()
  ret void
}

; With +reserve-x21, X19/X20 are unaffected: this keeps the usual paired save
; and compact unwind. With +reserve-x20, only X19 is saved.
define void @clobber_x19_pair() nounwind uwtable(sync) {
; X21-LABEL: _clobber_x19_pair:
; X21:         stp x20, x19, [sp, #-16]!
; X21:         ldp x20, x19, [sp], #16
; X21:         ret
; X20-LABEL: _clobber_x19_pair:
; X20:         str x19, [sp, #-16]!
; X20:         ldr x19, [sp], #16
; X20:         ret
  call void asm sideeffect "", "~{x19},~{x20}"()
  ret void
}

; uwtable(sync) is used so that no epilogue CFI is emitted, which compact
; unwind cannot represent; otherwise every function here would get DWARF.
; With +reserve-x21, _clobber_x22 must use DWARF (mode 0x03) rather than the
; X21/X22 pair, while the X19/X20 functions keep a frameless compact encoding
; (mode 0x02, 16-byte stack, X19/X20 pair bit 0x1).
; UNWIND-LABEL: Contents of __compact_unwind section:
; UNWIND:         start: 0x0
; UNWIND-NEXT:    length:
; UNWIND-NEXT:    compact encoding: 0x03000000
; UNWIND:         start: 0xc _clobber_x19
; UNWIND-NEXT:    length:
; UNWIND-NEXT:    compact encoding: 0x02001001
; UNWIND:         start: 0x18 _clobber_x19_pair
; UNWIND-NEXT:    length:
; UNWIND-NEXT:    compact encoding: 0x02001001
