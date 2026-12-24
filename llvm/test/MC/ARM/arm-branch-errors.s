@ RUN: not llvm-mc -triple=armv7-apple-darwin < %s 2>&1 | FileCheck %s

@------------------------------------------------------------------------------
@ Branch targets destined for ARM mode must == 0 (mod 4), otherwise (mod 2).
@------------------------------------------------------------------------------

        b #2
        bl #2
        beq #2

@ CHECK: error: invalid instruction, any one of the following would fix this:
@ CHECK:        b #2
@ CHECK: note: invalid operand for instruction
@ CHECK: note: instruction requires: thumb
@ CHECK: error: invalid instruction, any one of the following would fix this:
@ CHECK:        bl #2
@ CHECK: note: instruction requires: thumb
@ CHECK: note: invalid operand for instruction
@ CHECK: error: invalid instruction, any one of the following would fix this:
@ CHECK:        beq #2
@ CHECK: note: invalid operand for instruction
@ CHECK: note: instruction requires: thumb

@------------------------------------------------------------------------------
@ BLX (immediate) is unconditional in ARM mode.
@------------------------------------------------------------------------------

        blxeq #2
        blxne target

@ CHECK: error: operand must be a register in range [r0, r15]
@ CHECK-NEXT:   blxeq #2
@ CHECK: error: invalid instruction, any one of the following would fix this:
@ CHECK-NEXT:   blxne target
@ CHECK: note: instruction requires: thumb
@ CHECK: note: operand must be a register in range [r0, r15]
