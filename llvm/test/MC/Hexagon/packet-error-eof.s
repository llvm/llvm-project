# Check that error recovery for an unavailable instruction in an incomplete
# packet stops at end of file instead of looping forever looking for '}'.
# RUN: not llvm-mc -triple=hexagon -mcpu=hexagonv68 -filetype=asm %s 2>&1 | FileCheck %s
# CHECK: error: invalid instruction

{
    V8 = VMEM(R0++M0)
