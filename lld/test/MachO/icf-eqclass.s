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

# CHECK-LABEL: <_main>:
_main:
# CHECK-NEXT: bl 0x[[#%x,]] <_f>
  bl _f
# CHECK-NEXT: bl 0x[[#%x,]] <_g>
  bl _g
  ret

.data
_d1: .quad 1
_d2: .quad 2

.subsections_via_symbols
