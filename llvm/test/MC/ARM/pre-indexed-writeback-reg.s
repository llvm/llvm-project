@ RUN: llvm-mc -triple=armv7a -show-inst < %s | FileCheck %s

@ The written-back base of the pre-indexed loads and stores is tied to a
@ sub-operand of the address, which the matcher leaves as an immediate: the
@ MCInst must name the register, as a tool reading it (llvm-mca) needs to
@ know which register the instruction writes.

.syntax unified

.thumb
str r8, [r12, #4]!
@ CHECK:      t2STR_PRE
@ CHECK-NEXT: <MCOperand Reg:R12>
@ CHECK-NEXT: <MCOperand Reg:R8>
@ CHECK-NEXT: <MCOperand Reg:R12>
strh r8, [r12, #2]!
@ CHECK:      t2STRH_PRE
@ CHECK-NEXT: <MCOperand Reg:R12>
ldr r1, [r4, #4]!
@ CHECK:      t2LDR_PRE
@ CHECK-NEXT: <MCOperand Reg:R1>
@ CHECK-NEXT: <MCOperand Reg:R4>
@ CHECK-NEXT: <MCOperand Reg:R4>
ldrd r1, r2, [r4, #8]!
@ CHECK:      t2LDRD_PRE
@ CHECK-NEXT: <MCOperand Reg:R1>
@ CHECK-NEXT: <MCOperand Reg:R2>
@ CHECK-NEXT: <MCOperand Reg:R4>
strd r1, r2, [r12, #8]!
@ CHECK:      t2STRD_PRE
@ CHECK-NEXT: <MCOperand Reg:R12>

.arm
str r1, [r4, #4]!
@ CHECK:      STR_PRE_IMM
@ CHECK-NEXT: <MCOperand Reg:R4>
@ CHECK-NEXT: <MCOperand Reg:R1>
@ CHECK-NEXT: <MCOperand Reg:R4>
ldr r1, [r4, #4]!
@ CHECK:      LDR_PRE_IMM
@ CHECK-NEXT: <MCOperand Reg:R1>
@ CHECK-NEXT: <MCOperand Reg:R4>
