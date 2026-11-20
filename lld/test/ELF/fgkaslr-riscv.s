# REQUIRES: riscv
# RUN: rm -rf %t && split-file %s %t && cd %t

# RUN: llvm-mc -filetype=obj -triple=riscv64-unknown-linux-gnu -mattr=+c,+relax -g rv.s -o rv.o
# RUN: ld.lld -z fgkaslr rv.o -o rv.elf
# RUN: llvm-readelf -S -l rv.elf | FileCheck %s --check-prefix=SEC
# SEC:      .gnu.fgkaslr      FGKASLR
# SEC-NEXT: .gnu.fgkaslr.rela FGKASLR_RELA
# SEC:      GNU_FGKASLR 0x{{[0-9a-f]+}} 0x0000000000000000 0x0000000000000000 0x{{[0-9a-f]+}} 0x000000 R 0x8

## Randomized .text chunks keep unrelaxed auipc+jalr so cross-chunk calls remain 4 KiB-relocatable,
## while intra-chunk must-link RV_BRANCH and RV_JAL are co-located with 0 FG relocs.
# RUN: llvm-objdump -d rv.elf | FileCheck %s --check-prefix=DISASM
# DISASM-LABEL: <rv_a>:
# DISASM-NEXT:    auipc ra,
# DISASM-NEXT:    jalr
# DISASM:         beq a0, a1, 0x{{[0-9a-f]+}} <rv_a_helper>
# DISASM-LABEL: <rv_a_helper>:
# DISASM-NEXT:    jal t0, 0x{{[0-9a-f]+}} <rv_a>

## Cross-chunk narrow PC-relative R_RISCV_BRANCH and R_RISCV_JAL are rejected cleanly.
# RUN: llvm-mc -filetype=obj -triple=riscv64-unknown-linux-gnu -mattr=+c br-err.s -o br-err.o
# RUN: not ld.lld -z fgkaslr --fgkaslr-policy=sequential br-err.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-BR
# ERR-BR: error: {{.*}} -z fgkaslr: narrow PC-relative relocation R_RISCV_BRANCH cannot cross chunks

# RUN: llvm-mc -filetype=obj -triple=riscv64-unknown-linux-gnu -mattr=+c jal-err.s -o jal-err.o
# RUN: not ld.lld -z fgkaslr --fgkaslr-policy=sequential jal-err.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-JAL
# ERR-JAL: error: {{.*}} -z fgkaslr: narrow PC-relative relocation R_RISCV_JAL cannot cross chunks

## Non-PIC R_RISCV_HI20 targeting randomized .text is rejected cleanly.
# RUN: llvm-mc -filetype=obj -triple=riscv64-unknown-linux-gnu -mattr=+c hi20-err.s -o hi20-err.o
# RUN: not ld.lld -z fgkaslr hi20-err.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-HI20
# ERR-HI20: error: {{.*}} -z fgkaslr: R_RISCV_HI20 cannot target randomized .text

## Cross-chunk .text - .text difference (ADD32 + SUB32) is rejected cleanly.
# RUN: llvm-mc -filetype=obj -triple=riscv64-unknown-linux-gnu -mattr=+c,+relax diff-err.s -o diff-err.o
# RUN: not ld.lld -z fgkaslr --fgkaslr-policy=sequential diff-err.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-DIFF
# ERR-DIFF: error: {{.*}} -z fgkaslr: difference relocation in .rodata crosses chunks

## Sorted table fields written as ".4byte sym - ." become ADD32/SUB32 pairs whose
## SUB32 base is a local assembler temporary (".L0 ") at the place: such .L
## temporaries inside a sorted table are not rejected as interior symbols.
# RUN: llvm-mc -filetype=obj -triple=riscv64-unknown-linux-gnu -mattr=+c,+relax tbl.s -o tbl.o
# RUN: llvm-readelf -s tbl.o | FileCheck %s --check-prefix=TBL-SYM
# TBL-SYM: NOTYPE LOCAL DEFAULT {{[0-9]+}} .L0{{ }}
# RUN: ld.lld -shared -Bsymbolic -z notext -z fgkaslr --fgkaslr-policy=sequential -T tbl.lds tbl.o -o tbl.elf
# RUN: llvm-readelf -S tbl.elf | FileCheck %s --check-prefix=TBL
# TBL: .gnu.fgkaslr FGKASLR

#--- rv.s
.option relax
.section .text.entry, "ax", @progbits
.globl _start
_start:
  call rv_a
  call rv_b
  ret

.section .text.a, "ax", @progbits
.globl rv_a
.type rv_a, @function
rv_a:
  call rv_b
  la a0, rv_b
  lui a1, %hi(ro_sym)
  addi a1, a1, %lo(ro_sym)
  .option push
  .option exact
  beq a0, a1, rv_a_helper
  .option pop
  .space 3000, 0
  ret

.section .text.a_helper, "ax", @progbits
.globl rv_a_helper
.type rv_a_helper, @function
rv_a_helper:
  jal t0, rv_a
  ret

.section .text.b, "ax", @progbits
.globl rv_b
.type rv_b, @function
rv_b:
  call rv_a
  .space 3000, 0
  ret

.section .rodata, "a", @progbits
.balign 4
.globl ro_sym
ro_sym:
  .word rv_a - ro_sym
  .word rv_b - ro_sym
  .dword rv_a

.section __ex_table, "a", @progbits
.balign 4
  .word rv_a - .
  .word rv_b - .

#--- br-err.s
.option exact
.section .text.b1, "ax", @progbits
.globl _start
_start:
  .space 3000, 0
  beq a0, a1, b2
  ret

.section .text.b2, "ax", @progbits
.globl b2
b2:
  .space 3000, 0
  ret

#--- jal-err.s
.section .text.j1, "ax", @progbits
.globl _start
_start:
  .space 3000, 0
  jal t0, j2
  ret

.section .text.j2, "ax", @progbits
.globl j2
j2:
  .space 3000, 0
  ret

#--- hi20-err.s
.section .text.h1, "ax", @progbits
.globl _start
_start:
  lui a1, %hi(h2)
  .space 3000, 0
  ret

.section .text.h2, "ax", @progbits
.globl h2
h2:
  .space 3000, 0
  ret

#--- diff-err.s
.section .text.entry, "ax", @progbits
.globl _start
_start:
  ret

.section .text.d1, "ax", @progbits
.globl d1
d1:
  .space 3000, 0
  ret

.section .text.d2, "ax", @progbits
.globl d2
d2:
  .space 3000, 0
  ret

.section .rodata, "a", @progbits
.balign 4
  .word d2 - d1

#--- tbl.s
.option relax
.section .text.head, "ax", @progbits
.globl _start
_start:
  call fn1
  ret

.section .text.1, "ax", @progbits
.globl fn1
.type fn1, @function
fn1:
  .rept 1100
  nop
  .endr
  ret

.section .text.2, "ax", @progbits
.globl fn2
.type fn2, @function
fn2:
  .rept 1100
  nop
  .endr
  ret

.section .rodata.tbl, "a", @progbits
.balign 4
.globl __tbl_start, __tbl_end
__tbl_start:
  .4byte fn1 - .
  .4byte fn2 - .
__tbl_end:

.section .init.rodata.fgkaslr, "a", @progbits
.balign 8
  .4byte 0x544b4746
  .2byte 1, 0
  .8byte __tbl_start
  .8byte __tbl_end
  .8byte 0
  .4byte 4
  .2byte 1, 0
  .2byte 0
  .byte 1, 3
  .4byte 0

#--- tbl.lds
SECTIONS {
  . = 0x100000;
  .text : {
    *(.text.head)
    __fgkaslr_start = .;
    *(.text .text.*)
    __fgkaslr_end = .;
  }
  . = ALIGN(0x1000);
  .rodata : { *(.rodata*) }
  .init.data : {
    . = ALIGN(8);
    __fgkaslr_tables_start = .;
    KEEP(*(.init.rodata.fgkaslr))
    __fgkaslr_tables_end = .;
  }
}
