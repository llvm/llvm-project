; RUN: llc -mtriple=bpfel < %s | FileCheck %s
; RUN: llc -mtriple=bpfel -function-sections -data-sections < %s | FileCheck %s

; libbpf accepts subprogram calls only into .text, and turns each data section
; into a map, so -data-sections would give every global its own map. The BPF
; backend ignores -function-sections and -data-sections. Explicit sections
; are kept.

; CHECK:      .text{{$}}
; CHECK-NOT:  .section
; CHECK:      helper:
; CHECK:      .section xdp,"ax",@progbits
; CHECK:      prog:
; CHECK:      call helper
; CHECK:      .section .bss,"aw",@nobits
; CHECK:      zeroed:
; CHECK:      .data{{$}}
; CHECK:      init:
; CHECK:      .section .rodata,"a",@progbits
; CHECK:      table:
; CHECK:      .section .maps,"aw",@progbits
; CHECK:      map:

@zeroed = global i64 0, align 8
@init = global i64 1, align 8
@table = constant [2 x i32] [i32 1, i32 2], align 4
@map = global i32 0, section ".maps", align 4

define internal i64 @helper(i64 %x) noinline {
  %v = load i64, ptr @init
  %r = add i64 %v, %x
  store i64 %r, ptr @zeroed
  ret i64 %r
}

define i64 @prog(i64 %x) section "xdp" {
  %t = load i32, ptr getelementptr inbounds nuw (i8, ptr @table, i64 4)
  %e = zext i32 %t to i64
  %r = call i64 @helper(i64 %e)
  ret i64 %r
}
