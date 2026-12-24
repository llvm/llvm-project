; RUN: llc -mtriple=bpfel < %s | FileCheck %s
; RUN: llc -mtriple=bpfel -filetype=obj < %s | llvm-readelf -S - | \
; RUN:   FileCheck %s --check-prefix=OBJ

; libbpf accepts subprogram calls only into .text. A function without an
; explicit section goes to .text even if it is cold or hot (the section
; prefix set by CodeGenPrepare). Explicit sections are kept.

; CHECK:      .text{{$}}
; CHECK-NOT:  .section
; CHECK:      cold_f:
; CHECK-NOT:  .section
; CHECK:      hot_f:
; CHECK:      .section .text.mine,"ax",@progbits
; CHECK:      explicit_f:
; CHECK:      .section xdp,"ax",@progbits
; CHECK:      prog:

; OBJ:     ] .text PROGBITS
; OBJ-NOT: ] .text.{{(unlikely|hot)}}
; OBJ:     ] .text.mine PROGBITS
; OBJ:     ] xdp PROGBITS

define internal i64 @cold_f(i64 %x) noinline cold {
  ret i64 %x
}

define internal i64 @hot_f(i64 %x) noinline hot {
  ret i64 %x
}

define internal i64 @explicit_f(i64 %x) noinline section ".text.mine" {
  ret i64 %x
}

define i64 @prog(i64 %x) section "xdp" {
  %a = call i64 @cold_f(i64 %x)
  %b = call i64 @hot_f(i64 %a)
  %c = call i64 @explicit_f(i64 %b)
  ret i64 %c
}
