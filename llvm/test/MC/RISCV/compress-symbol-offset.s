# RUN: llvm-mc -triple=riscv32 -mattr=+c,+xqcilb %s \
# RUN:   | FileCheck --check-prefix=ASM %s
# RUN: llvm-mc -filetype=obj -triple=riscv32 -mattr=+c,+xqcilb,-relax %s \
# RUN:   | llvm-objdump -dr -M no-aliases --mattr=+xqcilb --no-show-raw-insn - \
# RUN:   | FileCheck --check-prefix=NORELAX %s
# RUN: llvm-mc -filetype=obj -triple=riscv32 -mattr=+c,+xqcilb,+relax %s \
# RUN:   | llvm-objdump -dr -M no-aliases --mattr=+xqcilb --no-show-raw-insn - \
# RUN:   | FileCheck --check-prefix=RELAX %s

## A branch or jump whose target is a symbol plus an offset is compressed, and
## printed with its aliases, just like one whose target is a bare symbol.

T:
  nop
  beq a0, zero, T+2
  bne a0, zero, T+2
  jal zero, T+2
  jal ra, T+2
  qc.e.j T+2
  qc.e.jal T+2
  call foo
  beq a0, zero, T+2

# ASM:      beqz a0, T+2
# ASM-NEXT: bnez a0, T+2
# ASM-NEXT: j T+2
# ASM-NEXT: jal T+2
# ASM-NEXT: j T+2
# ASM-NEXT: jal T+2
# ASM:      beqz a0, T+2

# NORELAX-LABEL: <T>:
# NORELAX-NEXT:   0: c.nop
# NORELAX-NEXT:   2: c.beqz a0, 0x2 <T+0x2>
# NORELAX-NEXT:   4: c.bnez a0, 0x2 <T+0x2>
# NORELAX-NEXT:   6: c.j 0x2 <T+0x2>
# NORELAX-NEXT:   8: c.jal 0x2 <T+0x2>
# NORELAX-NEXT:   a: c.j 0x2 <T+0x2>
# NORELAX-NEXT:   c: c.jal 0x2 <T+0x2>
# NORELAX-NEXT:   e: auipc ra, 0x0
# NORELAX-NEXT:     R_RISCV_CALL_PLT foo
# NORELAX-NEXT:  12: jalr ra, 0x0(ra)
# NORELAX-NEXT:  16: c.beqz a0, 0x2 <T+0x2>

## With linker relaxation, the target after the call is only known at link time.
# RELAX-LABEL: <T>:
# RELAX:         16: c.beqz a0, 0x16 <T+0x16>
# RELAX-NEXT:      R_RISCV_RVC_BRANCH T+0x2
