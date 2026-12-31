; RUN: not llc -mtriple=avr -mcpu=atmega328p < %s -o /dev/null 2>&1 \
; RUN:   | FileCheck %s

; An asm goto's memory operand more than 62 bytes into the frame is addressed
; from Z, since Y can't be moved back after the asm on every path. Here Z
; holds one of the asm's inputs, so there's no register to address it from.

declare void @use(ptr)

; CHECK: error: asm goto cannot address a far stack operand while r31:r30 is in use
define void @test_z_in_use(i16 %x) {
entry:
  %m = alloca i16
  %buf = alloca [100 x i8]
  call void @use(ptr %buf)
  callbr void asm "; asm goto $0 $1 ${2:l}", "*m,z,!i"(ptr elementtype(i16) %m, i16 %x)
          to label %ft [label %ind]

ft:
  call void @use(ptr %buf)
  ret void

ind:
  call void @use(ptr %buf)
  ret void
}
