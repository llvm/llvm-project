; RUN: llc -mtriple=aarch64-- -stop-after=finalize-isel -verify-machineinstrs < %s | FileCheck %s

; An i8 output lives in a 32-bit register. Each successor reads the i8 from
; that register, and nothing converts it after the asm, so that the asm can be
; a terminator.
; See X86/callbr-asm-terminator-isel.ll for the other kinds of output.
;
; The checks are hand-written so that they state the invariant.

declare void @use8(i8)
declare void @other8(i8)

define void @test_truncated_output() {
; CHECK-LABEL: name: test_truncated_output
; CHECK:       bb.0.entry:
; CHECK:         INLINEASM_BR &"", attdialect, regdef:{{[A-Za-z0-9_]+}}, def [[R:%[0-9]+]], imm, %bb.[[IND:[0-9]+]]
; CHECK-NEXT:    B %bb.[[DEF:[0-9]+]]
; CHECK:       bb.[[DEF]].a:
; CHECK:         $w0 = COPY [[R]]
; CHECK:       bb.[[IND]].b
; CHECK:         $w0 = COPY [[R]]
entry:
  %r = callbr i8 asm "", "=r,!i"() to label %a [label %b]
a:
  call void @use8(i8 %r)
  ret void
b:
  call void @other8(i8 %r)
  ret void
}
