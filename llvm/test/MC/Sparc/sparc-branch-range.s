## A branch displacement resolved by the assembler must fit in its field and
## be a multiple of 4. Reject one that does not instead of truncating it.
# RUN: not llvm-mc -triple=sparcv9 -mattr=+osa2011 -filetype=obj %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error:
# RUN: llvm-mc -triple=sparcv9 -mattr=+osa2011 -filetype=obj %s --defsym OK=1 -o - | llvm-objdump -d --mattr=+osa2011 - | FileCheck %s --check-prefix=OBJ

## Bicc: 22-bit word displacement.
# OBJ:      0: 10 9f ff ff   ba 0x7ffffc
# OBJ-NEXT: 4: 10 a0 00 00   ba 0xffffffffff800004
ba .+0x7ffffc
ba .-0x800000
## BPcc: 19-bit word displacement.
# OBJ-NEXT: 8: 10 4b ff ff   ba %icc, 0x100004
# OBJ-NEXT: c: 10 4c 00 00   ba %icc, 0xfffffffffff0000c
ba %icc, .+0xffffc
ba %icc, .-0x100000
## BPr: 16-bit word displacement.
# OBJ-NEXT: 10: 02 d8 7f ff  brz %g1, 0x2000c
# OBJ-NEXT: 14: 02 e8 40 00  brz %g1, 0xfffffffffffe0014
brz %g1, .+0x1fffc
brz %g1, .-0x20000
## CBcond: 10-bit word displacement.
# OBJ-NEXT: 18: 12 c8 5f e2  cwbe %g1, %g2, 0x814
# OBJ-NEXT: 1c: 12 d0 40 02  cwbe %g1, %g2, 0xfffffffffffff81c
cwbe %g1, %g2, .+0x7fc
cwbe %g1, %g2, .-0x800

.ifndef OK
# CHECK: [[#@LINE+1]]:5: error: branch target out of range
ba .+0x800000
# CHECK: [[#@LINE+1]]:5: error: branch target out of range
ba .-0x800004
# CHECK: [[#@LINE+1]]:5: error: branch target is not 4-byte aligned
ba .+2
# CHECK: [[#@LINE+1]]:11: error: branch target out of range
ba %icc, .+0x100000
# CHECK: [[#@LINE+1]]:11: error: branch target out of range
ba %icc, .-0x100004
# CHECK: [[#@LINE+1]]:11: error: branch target is not 4-byte aligned
ba %icc, .+2
# CHECK: [[#@LINE+1]]:11: error: branch target out of range
brz %g1, .+0x20000
# CHECK: [[#@LINE+1]]:11: error: branch target out of range
brz %g1, .-0x20004
# CHECK: [[#@LINE+1]]:11: error: branch target is not 4-byte aligned
brz %g1, .+2
# CHECK: [[#@LINE+1]]:17: error: branch target out of range
cwbe %g1, %g2, .+0x800
# CHECK: [[#@LINE+1]]:17: error: branch target out of range
cwbe %g1, %g2, .-0x804
# CHECK: [[#@LINE+1]]:17: error: branch target is not 4-byte aligned
cwbe %g1, %g2, .+2
.endif
