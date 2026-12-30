# REQUIRES: mips
## The implicit addend of e.g. R_MIPS_HI16 is split between two relocations.
## Check that -r takes the low half into account when it updates the high half.

# RUN: llvm-mc -filetype=obj -triple=mips %s -o %t.o
# RUN: ld.lld -r %t.o %t.o -o %t.r
# RUN: llvm-objdump -dr --no-show-raw-insn --no-print-imm-hex %t.r | FileCheck %s

# RUN: llvm-mc -filetype=obj -triple=mipsel %s -o %t.el.o
# RUN: ld.lld -r %t.el.o %t.el.o -o %t.el.r
# RUN: llvm-objdump -dr --no-show-raw-insn --no-print-imm-hex %t.el.r | FileCheck %s

# RUN: llvm-mc -filetype=obj -triple=mips -mattr=micromips %s -o %t.mm.o
# RUN: ld.lld -r %t.mm.o %t.mm.o -o %t.mm.r
# RUN: llvm-objdump -dr --mattr=micromips --no-show-raw-insn --no-print-imm-hex %t.mm.r | FileCheck %s

# RUN: llvm-mc -filetype=obj -triple=mips -mcpu=mips32r6 --defsym R6=1 %s -o %t.r6.o
# RUN: ld.lld -r %t.r6.o %t.r6.o -o %t.r6.r
# RUN: llvm-objdump -dr --no-show-raw-insn --no-print-imm-hex %t.r6.r | FileCheck --check-prefix=R6 %s

## The first copy does not move. The section symbols of the second copy are at
## .a+0x14000 and .b+0x19000.
# CHECK:      lui   $4, 0
# CHECK:      lui   $5, 0
# CHECK:      addiu $4, $4, 20480
# CHECK:      lui   $6, 1
# CHECK:      addiu $6, $6, -24576
# CHECK:      lw    $7, 0($gp)
# CHECK:      addiu $7, $7, 20480
# CHECK:      lui   $4, 2
# CHECK-NEXT:   R_{{(MICRO)?MIPS}}_HI16 .a
# CHECK-NEXT: lui   $5, 2
# CHECK-NEXT:   R_{{(MICRO)?MIPS}}_HI16 .a
# CHECK-NEXT: addiu $4, $4, -28672
# CHECK-NEXT:   R_{{(MICRO)?MIPS}}_LO16 .a
# CHECK-NEXT: lui   $6, 2
# CHECK-NEXT:   R_{{(MICRO)?MIPS}}_HI16 .b
# CHECK-NEXT: addiu $6, $6, 12288
# CHECK-NEXT:   R_{{(MICRO)?MIPS}}_LO16 .b
# CHECK-NEXT: lw    $7, 2($gp)
# CHECK-NEXT:   R_{{(MICRO)?MIPS}}_GOT16 .a
# CHECK-NEXT: addiu $7, $7, -28672
# CHECK-NEXT:   R_{{(MICRO)?MIPS}}_LO16 .a

# R6:         auipc $4, 0
# R6:         addiu $4, $4, 20484
# R6:         auipc $4, 2
# R6-NEXT:      R_MIPS_PCHI16 .a
# R6-NEXT:    addiu $4, $4, -28668
# R6-NEXT:      R_MIPS_PCLO16 .a

  .text
.ifdef R6
  auipc $4, %pcrel_hi(.a+0x5000)
  addiu $4, $4, %pcrel_lo(.a+0x5004)
.else
  lui   $4, %hi(a)
  lui   $5, %hi(a)
  addiu $4, $4, %lo(a)
  lui   $6, %hi(b)
  addiu $6, $6, %lo(b)
  lw    $7, %got(a)($gp)
  addiu $7, $7, %lo(a)
.endif

  .section .a,"aw",@nobits
  .space 0x5000
a:
  .space 0xf000

  .section .b,"aw",@nobits
  .space 0xa000
b:
  .space 0xf000
