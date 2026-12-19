; Before MIPS IV the select pseudos are expanded into branches. When that
; happens inside a call sequence, the new blocks must carry the call frame
; size, or the machine verifier complains.

; RUN: llc -mtriple=mipsel-linux-gnu -mcpu=mips1 -verify-machineinstrs < %s \
; RUN:   | FileCheck %s
; RUN: llc -mtriple=mipsel-linux-gnu -mcpu=mips3 -verify-machineinstrs < %s \
; RUN:   | FileCheck %s

declare void @g(i64, i32, i32, i32)

define void @shift_arg(i64 %a, i32 %b) {
; CHECK-LABEL: shift_arg:
; CHECK:         jal g
  %bb = zext i32 %b to i64
  %s = shl i64 %a, %bb
  call void @g(i64 %s, i32 %b, i32 %b, i32 %b)
  ret void
}
