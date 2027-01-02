; RUN: llc < %s -mtriple=m68k-linux-gnu -mcpu=M68020 -verify-machineinstrs -relocation-model=pic | FileCheck %s
; RUN: llc < %s -mtriple=m68k-linux-gnu -mcpu=M68020 -verify-machineinstrs -relocation-model=pic -code-model=large | FileCheck %s
; RUN: llc < %s -mtriple=m68k-linux-gnu -mcpu=M68020 -relocation-model=pic -filetype=obj -o - | llvm-readobj -r - | FileCheck %s --check-prefix=RELOC
; RUN: llc < %s -mtriple=m68k-linux-gnu -mcpu=M68020 -verify-machineinstrs -relocation-model=static | FileCheck %s --check-prefix=STATIC

; A 68020 reaches everything with 32-bit displacements.

; RELOC-NOT: R_68K_{{[A-Z]*}}16
; RELOC-DAG: R_68K_PC32 .bss 0x2
; RELOC-DAG: R_68K_GOTPCREL32 g 0x2
; RELOC-DAG: R_68K_PLT32 far 0x0
; RELOC-NOT: R_68K_{{[A-Z]*}}16

@l = internal global i32 0
@g = external global i32

declare i32 @far(i32)

define i32 @data() nounwind {
; CHECK-LABEL: data:
; CHECK-DAG: lea (l,%pc), %a{{[01]}}
; CHECK-DAG: lea (g@GOTPCREL,%pc), %a{{[01]}}
; STATIC-LABEL: data:
; STATIC-DAG: move.l l, %d{{[01]}}
; STATIC-DAG: move.l #g, %a{{[01]}}
  %v = load volatile i32, ptr @l
  %w = load volatile i32, ptr @g
  %r = add i32 %v, %w
  ret i32 %r
}

define i32 @calls(i32 %a) nounwind {
; CHECK-LABEL: calls:
; CHECK: bsr.l far@PLT
; STATIC-LABEL: calls:
; STATIC: jsr far
  %r = call i32 @far(i32 %a)
  %s = add i32 %r, 1
  ret i32 %s
}

define i32 @tail_call(i32 %a) nounwind {
; CHECK-LABEL: tail_call:
; CHECK: bra far@PLT
  %r = tail call i32 @far(i32 %a)
  ret i32 %r
}
