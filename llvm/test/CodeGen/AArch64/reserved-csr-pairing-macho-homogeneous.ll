; RUN: llc -mtriple=arm64-apple-macos -mattr=+reserve-x21 \
; RUN:   -verify-machineinstrs < %s | FileCheck %s \
; RUN:   --implicit-check-not=x21 --implicit-check-not=w21
; RUN: llc -mtriple=arm64-apple-macos -mattr=+reserve-x21 \
; RUN:   -homogeneous-prolog-epilog -verify-machineinstrs < %s | FileCheck %s \
; RUN:   --implicit-check-not=x21 --implicit-check-not=w21
; RUN: llc -mtriple=arm64-apple-macos -mattr=+reserve-x21 \
; RUN:   -homogeneous-prolog-epilog -verify-machineinstrs -filetype=obj \
; RUN:   < %s -o %t.o
; RUN: llvm-objdump --unwind-info %t.o | FileCheck %s --check-prefix=UNWIND

; minsize makes the homogeneous prologue/epilogue optimization eligible when
; enabled. It must not re-enable saving the user-reserved X21 partner after
; compact-unwind pairing has been ruled out. Check both option settings.
define void @homogeneous() minsize nounwind uwtable(sync) {
; CHECK-LABEL: _homogeneous:
; CHECK:         {{stp|str}} {{.*}}x22,
; CHECK:         .cfi_offset w22,
; CHECK:         {{ldp|ldr}} {{.*}}x22,
; CHECK:         ret
  call void asm sideeffect "", "~{x22}"()
  ret void
}

; X22 must use DWARF unwinding rather than claiming the X21/X22 pair.
; UNWIND-LABEL: Contents of __compact_unwind section:
; UNWIND:       compact encoding: 0x03000000
