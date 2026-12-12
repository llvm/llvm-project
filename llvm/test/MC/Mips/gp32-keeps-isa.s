# -gp64 selects 32-bit GPRs. It must not also turn off MIPS III and later,
# which used to imply 64-bit GPRs.

# RUN: llvm-mc %s -triple=mipsel -mcpu=mips3 -mattr=-gp64 -filetype=obj \
# RUN:   | llvm-readobj -A - | FileCheck %s

# CHECK: ISA: MIPS3
# CHECK: GPR size: 32

        lld     $2, 0($4)
