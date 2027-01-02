; RUN: llc -mtriple=arm64-apple-macos -mattr=+reserve-x20 \
; RUN:   -verify-machineinstrs < %s | FileCheck %s \
; RUN:   --implicit-check-not=x20 --implicit-check-not=w20
; RUN: llc -mtriple=arm64-apple-macos -mattr=+reserve-x20 \
; RUN:   -verify-machineinstrs -filetype=obj < %s -o %t.o
; RUN: llvm-objdump --unwind-info %t.o | FileCheck %s --check-prefix=UNWIND

; A dynamically sized allocation combined with stack realignment requires
; X19 as a base pointer. Include this mandatory save when deciding whether
; compact unwind pairing is possible, even though X19 is not clobbered by
; the inline assembly. Its user-reserved partner X20 must not be saved.
define void @base_pointer(i64 %n) nounwind uwtable(sync) {
; CHECK-LABEL: _base_pointer:
; CHECK:         {{stp|str}} {{.*}}x19,
; CHECK:         mov x19, sp
; CHECK:         .cfi_offset w19,
; CHECK:         {{ldp|ldr}} {{.*}}x19,
; CHECK:         ret
  %fixed = alloca [32 x i8], align 32
  %dynamic = alloca i8, i64 %n, align 16
  call void asm sideeffect "", "r,r"(ptr %fixed, ptr %dynamic)
  ret void
}

; Without X20, the X19 save cannot be described by a compact unwind pair.
; UNWIND-LABEL: Contents of __compact_unwind section:
; UNWIND:       compact encoding: 0x03000000
