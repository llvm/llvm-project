# RUN: llvm-mc --verify -filetype=obj %s -triple=riscv32 -mattr=+relax,+xqcili -o /dev/null
# RUN: llvm-mc -filetype=obj %s -triple=riscv32 -mattr=-relax,+xqcili -o - \
# RUN:   | llvm-objdump -d -M no-aliases --mattr=+xqcili - \
# RUN:   | FileCheck --check-prefix=NORELAX %s

## With linker relaxation, the distance between two labels that span a
## relaxable instruction is not known until link time. Instruction fields have
## no ADD/SUB relocation pair, so this must be diagnosed instead of crashing or
## emitting bogus relocations.

li t0, (9f - 0f)          # expected-error {{unsupported symbol difference in instruction}}
li t0, 0f - 9f + 4        # expected-error {{unsupported symbol difference in instruction}}
qc.e.li t0, 9f - 0f       # expected-error {{unsupported symbol difference in instruction}}
beq a0, a1, 9f - 0f       # expected-error {{unsupported symbol difference in instruction}}
jal 9f - 0f               # expected-error {{unsupported symbol difference in instruction}}
## Only `sym - .` with `.` at the instruction itself is a reference to `sym`.
beq a0, a1, . - 0f        # expected-error {{unsupported symbol difference in instruction}}
0:
  call foo
9:
  ret

## Without relaxation the difference is resolved at assembly time.
# NORELAX:      addi t0, zero, 0x8
# NORELAX-NEXT: addi t0, zero, -0x4
# NORELAX-NEXT: qc.e.li t0, 0x8
