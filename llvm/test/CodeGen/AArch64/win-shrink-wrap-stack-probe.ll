; RUN: llc -mtriple=aarch64-w64-windows-gnu -verify-machineinstrs %s -o - \
; RUN:   | FileCheck %s --check-prefixes=ASM,DEFAULT
; RUN: llc -mtriple=aarch64-w64-windows-gnu -code-model=large -verify-machineinstrs %s -o - \
; RUN:   | FileCheck %s --check-prefixes=ASM,LARGE

; The nest argument keeps x15 live into the shrink-wrapped prologue.
; Saving and restoring it around __chkstk must each consume an unwind slot.
define i32 @live_x15_probe(i1 %skip, ptr nest %context) uwtable {
; ASM-LABEL: live_x15_probe:
; ASM-NOT: .seh_proc
; ASM: tbz w0, #0,
; ASM: .seh_proc live_x15_probe
; ASM: mov [[SCRATCH:x[0-9]+]], x15
; ASM-NEXT: .seh_nop
; ASM-NEXT: mov x15, #512
; ASM-NEXT: .seh_nop
; DEFAULT-NEXT: bl __chkstk
; LARGE-NEXT: adrp x16, __chkstk
; LARGE-NEXT: add x16, x16, :lo12:__chkstk
; LARGE-NEXT: .seh_nop
; LARGE-NEXT: .seh_nop
; LARGE-NEXT: blr x16
; ASM-NEXT: .seh_nop
; ASM-NEXT: sub sp, sp, x15, lsl #4
; ASM-NEXT: .seh_stackalloc 8192
; ASM-NEXT: mov x15, [[SCRATCH]]
; ASM-NEXT: .seh_nop
; ASM-NEXT: .seh_endprologue
entry:
  %buffer = alloca [8192 x i8], align 16
  br i1 %skip, label %exit, label %slow

slow:
  %r = call i32 @consume(ptr nest %context, ptr %buffer)
  ret i32 %r

exit:
  ret i32 0
}

declare i32 @consume(ptr nest, ptr)
