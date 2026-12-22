# RUN: llvm-mc --verify=expected,relax -filetype=obj -triple=riscv64 -mattr=+relax %s -o /dev/null
# RUN: llvm-mc --verify=expected,norelax -filetype=obj -triple=riscv64 -mattr=-relax %s -o /dev/null

## With linker relaxation, the distance between two labels that span a relaxable
## instruction is not known until link time. Instruction fields have
## no ADD/SUB relocation pair, so this must be diagnosed instead of crashing or
## emitting bogus relocations.
li t0, 9f - 0f # relax-error:11 {{unsupported symbol difference in instruction}}

## A symbolic PC-relative operand must be a symbol plus a constant.
beq a0, a1, 9f - 0f # expected-error:16 {{unsupported symbol difference in PC-relative operand}}
beq a0, a1, 9f - . # expected-error:16 {{unsupported symbol difference in PC-relative operand}}
jal 9f - 0f # expected-error:8 {{unsupported symbol difference in PC-relative operand}}
# norelax-error@+2:15 {{unsupported symbol difference in PC-relative operand}}
# relax-error@+1:15 {{expected relocatable expression}}
1: auipc t0, %pcrel_hi(9f - 0f)

0:
  call foo
9:
  ret
