# RUN: not llvm-mc -triple=hexagon -filetype=asm %s 2>&1 | FileCheck %s

## A directional label reference cannot be negated.

1:
jump -1f
# CHECK: :[[@LINE-1]]:6: error: invalid operand
jump -1b
# CHECK: :[[@LINE-1]]:6: error: invalid operand
1:
