// REQUIRES: system-linux

// Check that references and the symbol table entry for __EH_FRAME_BEGIN__ are
// updated to the regenerated .eh_frame section.

// RUN: llvm-mc -filetype=obj -triple aarch64-unknown-linux %s -o %t.o
// RUN: ld.lld -q %t.o -o %t.exe
// RUN: llvm-readelf -SW -s %t.exe | FileCheck %s --check-prefix=INPUT
// RUN: llvm-bolt %t.exe --skip-funcs=deregister -o %t.bolt.exe
// RUN: llvm-readelf -SW -s %t.bolt.exe | FileCheck %s --check-prefix=SYMTAB
// RUN: llvm-objdump -h -d --no-show-raw-insn %t.bolt.exe \
// RUN:   | FileCheck %s --check-prefix=AARCH64

  .section .eh_frame,"a",@progbits
  // Place the local registration anchor between the CIE and the FDE.
.Lcie:
  .long .Lcie_end - .Lcie - 4
  .long 0
  .byte 1
  .asciz "zR"
  .byte 1, 0x78, 30, 1, 0x1b
  .byte 0x0c, 31, 0
.Lcie_end:

  .type __EH_FRAME_BEGIN__,@object
__EH_FRAME_BEGIN__:
  .long .Lfde_end - __EH_FRAME_BEGIN__ - 4
  .long . - .Lcie
.Lpc:
  .long 0
  .reloc .Lpc, R_AARCH64_PREL32, _start
  .long .Lend - _start
  .quad 0
.Lfde_end:

  .text
  .globl _start
  .type _start,@function
_start:
  adrp x0, __EH_FRAME_BEGIN__
  mov x2, x3
  add x0, x0, :lo12:__EH_FRAME_BEGIN__
  // A write to w1 kills the page computed in x1.
  adrp x1, __EH_FRAME_BEGIN__
  mov w1, w2
  add x1, x1, :lo12:__EH_FRAME_BEGIN__
  ret
.Lend:
  .size _start, .-_start

// A skipped function must use the same address as the rewritten code.
  .globl deregister
  .type deregister,@function
deregister:
  adrp x0, __EH_FRAME_BEGIN__
  nop
  add x0, x0, :lo12:__EH_FRAME_BEGIN__
  ret
  .size deregister, .-deregister

// INPUT: {{\[ *}}[[#IN_IDX:]]] .eh_frame PROGBITS [[#%x, IN_ADDR:]]
// INPUT: [[#IN_ADDR + 0x14]] 0 OBJECT LOCAL DEFAULT [[#IN_IDX]] __EH_FRAME_BEGIN__

// SYMTAB: {{\[ *}}[[#IDX:]]] .eh_frame PROGBITS [[#%x, ADDR:]]
// SYMTAB: [[#ADDR]] 0 OBJECT LOCAL DEFAULT [[#IDX]] __EH_FRAME_BEGIN__

// AARCH64: [[#]] .bolt.org.eh_frame {{[0-9a-f]+}} [[#%x, OLD_FRAME:]] DATA
// AARCH64: [[#]] .eh_frame {{[0-9a-f]+}} [[#%x, EH_FRAME:]] DATA
// AARCH64: <deregister>:
// AARCH64-NEXT: adrp x0, 0x[[#%x, DEREG_PAGE:]]
// AARCH64-NEXT: nop
// AARCH64-NEXT: add x0, x0, #0x[[#EH_FRAME - DEREG_PAGE]]
// AARCH64: [[#%x, START:]] <_start>:
// AARCH64-NEXT: [[#START]]: adrp x0, 0x[[#%x, PAGE:]]
// AARCH64-NEXT: mov x2, x3
// AARCH64-NEXT: [[#START + 8]]: add x0, x0, #0x[[#EH_FRAME - PAGE]]
// AARCH64-NEXT: adrp x1, 0x[[#%x, OLD_PAGE:]]
// AARCH64-NEXT: mov w1, w2
// AARCH64-NEXT: add x1, x1, #0x[[#OLD_FRAME + 0x14 - OLD_PAGE]]
