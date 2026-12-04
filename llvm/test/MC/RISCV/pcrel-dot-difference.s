# RUN: llvm-mc -filetype=obj -triple=riscv32 -mattr=+c,-relax %s \
# RUN:   | llvm-objdump -dr -M no-aliases --no-show-raw-insn - \
# RUN:   | FileCheck --check-prefix=NORELAX %s
# RUN: llvm-mc -filetype=obj -triple=riscv32 -mattr=+c,+relax %s \
# RUN:   | llvm-objdump -dr -M no-aliases --no-show-raw-insn - \
# RUN:   | FileCheck --check-prefix=RELAX %s

## The target of a branch or jump is an offset from the instruction, so
## `sym - .` (where `.` is the instruction) is a reference to `sym`. It must be
## resolved as such, or relocated against `sym` when the distance is only known
## at link time, as GNU as does.

X:
  call foo
  beq a0, a1, X - .
  jal X - .
  c.j X - .
  c.beqz a0, X - . + 2
  beq a0, a1, Y - .
## Relaxed to a branch over a jump; the jump still targets Z.
  bnez a0, Z - .
  call foo
Y:
  ret
.space 8000
Z:
  ret

# NORELAX-LABEL: <X>:
# NORELAX:       8: beq a0, a1, 0x0 <X>
# NORELAX-NEXT:  c: jal ra, 0x0 <X>
# NORELAX-NEXT: 10: c.j 0x0 <X>
# NORELAX-NEXT: 12: c.beqz a0, 0x2 <X+0x2>
# NORELAX-NEXT: 14: beq a0, a1, 0x26 <Y>
# NORELAX-NEXT: 18: c.beqz a0, 0x1e <X+0x1e>
# NORELAX-NEXT: 1a: jal zero, 0x1f68 <Z>

# RELAX-LABEL: <X>:
# RELAX:            8: beq a0, a1, 0x8 <X+0x8>
# RELAX-NEXT:   00000008: R_RISCV_BRANCH X{{$}}
# RELAX-NEXT:       c: jal ra, 0xc <X+0xc>
# RELAX-NEXT:   0000000c: R_RISCV_JAL X{{$}}
# RELAX-NEXT:   0000000c: R_RISCV_RELAX *ABS*
# RELAX-NEXT:      10: c.j 0x10 <X+0x10>
# RELAX-NEXT:   00000010: R_RISCV_RVC_JUMP X{{$}}
# RELAX-NEXT:      12: c.beqz a0, 0x12 <X+0x12>
# RELAX-NEXT:   00000012: R_RISCV_RVC_BRANCH X+0x2
# RELAX-NEXT:      14: beq a0, a1, 0x14 <X+0x14>
# RELAX-NEXT:   00000014: R_RISCV_BRANCH Y{{$}}
# RELAX-NEXT:      18: c.beqz a0, 0x18 <X+0x18>
# RELAX-NEXT:   00000018: R_RISCV_RVC_BRANCH .L0
# RELAX-NEXT:      1a: jal zero, 0x1a <X+0x1a>
# RELAX-NEXT:   0000001a: R_RISCV_JAL Z{{$}}
