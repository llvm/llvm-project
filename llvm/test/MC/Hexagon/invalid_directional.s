# RUN: split-file %s %t
# RUN: llvm-mc -triple=hexagon -filetype=asm %t/negative.s -o /dev/null
# RUN: not llvm-mc -triple=hexagon -filetype=obj %t/negative.s -o /dev/null 2>&1 \
# RUN:   | FileCheck %s --check-prefix=NEG --implicit-check-not="LLVM ERROR" --implicit-check-not="Assertion"
# RUN: not llvm-mc -triple=hexagon -filetype=obj %t/not.s -o /dev/null 2>&1 \
# RUN:   | FileCheck %s --check-prefix=NOT --implicit-check-not="LLVM ERROR" --implicit-check-not="Assertion"
# RUN: not llvm-mc -triple=hexagon -filetype=obj %t/negative-symbol.s -o /dev/null 2>&1 \
# RUN:   | FileCheck %s --check-prefix=SYMBOL --implicit-check-not="LLVM ERROR" --implicit-check-not="Assertion"
# RUN: llvm-mc -triple=hexagon -filetype=obj %t/plus.s -o %t/plus.o
# RUN: llvm-mc -triple=hexagon -filetype=obj %t/plain.s -o %t/plain.o
# RUN: cmp %t/plus.o %t/plain.o

## Unary minus and its binary equivalent are parsed normally. Let relocation
## evaluation diagnose unsupported expressions instead of asserting.
# NEG-COUNT-4: error: expected relocatable expression
# NEG-COUNT-2: error: unsupported symbol difference in PC-relative operand
# NEG-NOT: error:

## Other unsupported unary expressions also receive normal relocation errors.
# NOT: error: expected relocatable expression
# NOT-NOT: Assertion

## Negated named symbols in non-branch operands must not assert either.
# SYMBOL: error: expected relocatable expression

#--- negative.s
nop
1:
jump -1f
jump -1b
jump 0 - 1f
jump 0 - 1b
1:
nop

#--- not.s
nop
1:
jump ~1b
jump -1 ^ 1b

#--- negative-symbol.s
r0 = add(r0, #-symbol)

## Unary plus, including nested expressions, produces the same object as the
## equivalent expressions without unary plus.
#--- plus.s
nop
1:
jump +1f
jump +1b
jump +(1f + 4)
jump ++1b
1:
nop

#--- plain.s
nop
1:
jump 1f
jump 1b
jump 1f + 4
jump 1b
1:
nop
