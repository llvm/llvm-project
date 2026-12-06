# RUN: llvm-mc --disassemble %s -triple=sparcv9 2>&1 | FileCheck %s

0xff 0xdc 0xba 0x98
# CHECK: [[@LINE-1]]:1: warning: invalid instruction encoding

0xff 0xdc 0xba 0x98
# CHECK: [[@LINE-1]]:1: warning: invalid instruction encoding

## rcond 0 and 4 are reserved for movr, fmovr and branches on a register.

0x95 0x7a 0x00 0x09
# CHECK: [[@LINE-1]]:1: warning: invalid instruction encoding

0x85 0xaa 0x00 0xa4
# CHECK: [[@LINE-1]]:1: warning: invalid instruction encoding

0x00 0xca 0x00 0x04
# CHECK: [[@LINE-1]]:1: warning: invalid instruction encoding

0x95 0x7a 0x10 0x09
# CHECK: [[@LINE-1]]:1: warning: invalid instruction encoding

0x85 0xaa 0x10 0xa4
# CHECK: [[@LINE-1]]:1: warning: invalid instruction encoding

0x08 0xca 0x00 0x04
# CHECK: [[@LINE-1]]:1: warning: invalid instruction encoding
