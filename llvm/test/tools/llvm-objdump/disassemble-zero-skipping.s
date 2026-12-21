## This regression test uses VE target since it has 8 byte instruction size,
## alignment and instructions that have 4 bytes of leading zeroes in their encoding
## (e.g. nop). Skipping disassembling only the minimum of 4 consecutive zeroes
## would lead to losing alignment and incorrect disassembling.

# REQUIRES: ve-registered-target
# RUN: llvm-mc -triple=ve -filetype=obj %s -o %t
# RUN: llvm-objdump --no-print-imm-hex -d %t | FileCheck %s --check-prefixes=CHECK,SKIP --implicit-check-not='<unknown>'
# RUN: llvm-objdump --no-print-imm-hex -d --disassemble-zeroes %t | FileCheck %s --check-prefixes=CHECK,ZERO

## Zeroes are only skipped if they span at least two instructions, so that a
## single all-zero instruction is not hidden. Zeroes are skipped in multiples of
## the instruction size, so the seven leading zeroes of the NOP after each block
## of zeroes must not cause a skip into it. Keep the NOPs unlabeled so symbols
## do not bound the scan. The function branches over each block of zeroes and
## returns 42.

# CHECK-LABEL: <foo>:
# CHECK-NEXT:  0: 10 00 00 00 00 00 3f 18 br.l.t 16
# CHECK-NEXT:  8: 00 00 00 00 00 00 00 00 <unknown>
# CHECK-NEXT: 10: 00 00 00 00 00 00 00 79 nop
# CHECK-NEXT: 18: 18 00 00 00 00 00 3f 18 br.l.t 24
# SKIP-NEXT:  ...
# ZERO-NEXT:  20: 00 00 00 00 00 00 00 00 <unknown>
# ZERO-NEXT:  28: 00 00 00 00 00 00 00 00 <unknown>
# CHECK-NEXT: 30: 00 00 00 00 00 00 00 79 nop
# CHECK-NEXT: 38: 20 00 00 00 00 00 3f 18 br.l.t 32
# SKIP-NEXT:  ...
# ZERO-NEXT:  40: 00 00 00 00 00 00 00 00 <unknown>
# ZERO-NEXT:  48: 00 00 00 00 00 00 00 00 <unknown>
# ZERO-NEXT:  50: 00 00 00 00 00 00 00 00 <unknown>
# CHECK-NEXT: 58: 00 00 00 00 00 00 00 79 nop
# CHECK-NEXT: 60: 2a 00 00 00 00 00 00 06 lea %s0, 42
# CHECK-NEXT: 68: 00 00 00 00 8a 00 3f 19 b.l.t (, %s10)

.text
.p2align 3
.globl foo
.type foo, @function
foo:
  br.l.t 16       # jump over the zeroes to nop
  .zero 8         # one zero instruction: not skipped
  nop
  br.l.t 24       # jump over the zeroes to nop
  .zero 16        # two zero instructions: skipped
  nop
  br.l.t 32       # jump over the zeroes to nop
  .zero 24        # three zero instructions: all skipped
  nop
  lea %s0, 42
  b.l.t (, %s10)
.size foo, .-foo
