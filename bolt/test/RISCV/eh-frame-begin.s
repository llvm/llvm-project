# REQUIRES: system-linux

# Check that references and the symbol table entry for __EH_FRAME_BEGIN__ are
# updated to the regenerated .eh_frame section.

# RUN: llvm-mc -filetype=obj -triple riscv64-unknown-linux %s -o %t.o
# RUN: ld.lld -q %t.o -o %t.exe
# RUN: llvm-readelf -SW -s %t.exe | FileCheck %s --check-prefix=INPUT
# RUN: llvm-bolt %t.exe -o %t.bolt.exe
# RUN: llvm-readelf -SW -s %t.bolt.exe | FileCheck %s --check-prefix=SYMTAB
# RUN: llvm-objdump -h -d --no-show-raw-insn %t.bolt.exe \
# RUN:   | FileCheck %s --check-prefix=RISCV

  .section .eh_frame,"a",@progbits
  # Place the local registration anchor between the CIE and the FDE.
.Lcie:
  .long .Lcie_end - .Lcie - 4
  .long 0
  .byte 1
  .asciz "zR"
  .byte 1, 0x78, 1, 1, 0x1b
  .byte 0x0c, 2, 0
.Lcie_end:

  .type __EH_FRAME_BEGIN__,@object
__EH_FRAME_BEGIN__:
  .long .Lfde_end - __EH_FRAME_BEGIN__ - 4
  .long . - .Lcie
.Lpc:
  .long 0
  .reloc .Lpc, R_RISCV_32_PCREL, _start
  .long .Lend - _start
  .quad 0
.Lfde_end:

  .text
  .globl _start
  .type _start,@function
_start:
.Lpcrel_hi:
  auipc a0, %pcrel_hi(__EH_FRAME_BEGIN__)
  addi a0, a0, %pcrel_lo(.Lpcrel_hi)
  # Also reference the section directly. With no section symbol in the
  # linked file, the low relocation still identifies the defining AUIPC.
.Lanonymous:
  auipc a1, %pcrel_hi(.eh_frame + 0x14)
  mv a2, a3
  addi a1, a1, %pcrel_lo(.Lanonymous)
  ret
.Lend:
  .size _start, .-_start

# INPUT: {{\[ *}}[[#IN_IDX:]]] .eh_frame PROGBITS [[#%x, IN_ADDR:]]
# INPUT: [[#IN_ADDR + 0x14]] 0 OBJECT LOCAL DEFAULT [[#IN_IDX]] __EH_FRAME_BEGIN__

# SYMTAB: {{\[ *}}[[#IDX:]]] .eh_frame PROGBITS [[#%x, ADDR:]]
# SYMTAB: [[#ADDR]] 0 OBJECT LOCAL DEFAULT [[#IDX]] __EH_FRAME_BEGIN__

# RISCV: [[#]] .eh_frame {{[0-9a-f]+}} [[#%x, EH_FRAME:]] DATA
# RISCV: [[#%x, START:]] <_start>:
# RISCV-NEXT: [[#START]]: auipc a0, 0x0
# RISCV-NEXT: [[#START + 4]]: addi a0, a0, 0x[[#EH_FRAME - START]]
# RISCV-NEXT: [[#%x, HI:]]: auipc a1, 0x0
# RISCV-NEXT: mv a2, a3
# RISCV-NEXT: addi a1, a1, 0x[[#EH_FRAME - HI]]
