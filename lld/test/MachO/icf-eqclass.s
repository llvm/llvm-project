# REQUIRES: aarch64
# RUN: llvm-mc -filetype=obj -triple=arm64-apple-darwin %s -o %t.o
# RUN: %lld -arch arm64 --icf=all -o %t %t.o
# RUN: llvm-objdump -d %t | FileCheck %s

.text
.globl _main
_f:
  adrp x0, _d1@PAGE
  add x0, x0, _d1@PAGEOFF
  adrp x1, _d2@PAGE
  add x1, x1, _d2@PAGEOFF
  ret

_g:
  adrp x0, _d2@PAGE
  add x0, x0, _d2@PAGEOFF
  adrp x1, _d1@PAGE
  add x1, x1, _d1@PAGEOFF
  ret

_x:
  bl _z1
  bl _z2
  ret

_y:
  bl _z2
  bl _z1
  ret

_z1:
  mov w0, #8
  ret

_z2:
  mov w0, #100
.alt_entry _z2_alt
_z2_alt:
  ret

# CHECK-LABEL: <_main>:
_main:
# CHECK-NEXT: bl 0x[[#%x,]] <_f>
  bl _f
# CHECK-NEXT: bl 0x[[#%x,]] <_g>
  bl _g
# CHECK-NEXT: bl 0x[[#%x,]] <_x>
  bl _x
# CHECK-NEXT: bl 0x[[#%x,]] <_y>
  bl _y
  ret

.data
_d1: .quad 1
_d2: .quad 2

.subsections_via_symbols
