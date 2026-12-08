# REQUIRES: aarch64
# RUN: llvm-mc -filetype=obj -triple=arm64-apple-darwin %s -o %t.o
# RUN: %lld -arch arm64 --icf=all -o %t %t.o
# RUN: llvm-objdump -d %t | FileCheck %s

## _U is ineligible for ICF because it has an alternate entry point. The
## unwind records below make the candidate count exceed the input section
## count, which previously let _G's class ID collide with _U's. _X and _Y must
## remain separate because they call _U and _G in opposite orders.
.text
.globl _main
.p2align 2
_X:
  bl _U
  bl _G
  ret

_Y:
  bl _G
  bl _U
  ret

_G:
  mov w0, #8
  ret

_U:
  mov w0, #100
.alt_entry _U_alt
_U_alt:
  ret

# CHECK-LABEL: <_main>:
_main:
# CHECK-NEXT: bl 0x[[#%x,]] <_X>
  bl _X
# CHECK-NEXT: bl 0x[[#%x,]] <_Y>
  bl _Y
  ret

_pad_0:
  .cfi_startproc
  mov w0, #1000
  ret
  .cfi_endproc

_pad_1:
  .cfi_startproc
  mov w0, #1001
  ret
  .cfi_endproc

_pad_2:
  .cfi_startproc
  mov w0, #1002
  ret
  .cfi_endproc

_pad_3:
  .cfi_startproc
  mov w0, #1003
  ret
  .cfi_endproc

.subsections_via_symbols
