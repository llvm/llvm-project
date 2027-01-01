# RUN: not llvm-mc -triple=hexagon -filetype=obj %s -o /dev/null 2>&1 \
# RUN:   | FileCheck --implicit-check-not=error: --implicit-check-not="LLVM ERROR" %s

## A relocation specifier that has no matching fixup for the instruction is
## reported as an error at the instruction instead of aborting.

r0=memw(##foo@pcrel)
# CHECK: :[[@LINE-1]]:1: error: invalid fixup for instruction: relocation specifier 'PCREL' cannot be used here
# CHECK-NOT: LLVM ERROR

## The second immediate of combine cannot be extended. A symbolic expression
## with no relocation specifier has no matching unextended fixup.
r1:0 = combine(#0,#foo+4)
# CHECK: :[[@LINE-1]]:1: error: invalid fixup for instruction{{$}}
