# RUN: not llvm-mc -triple x86_64 %s 2>&1 | FileCheck %s

## PUSH2/POP2 are #UD if either register is rsp.

# CHECK: [[#@LINE+1]]:7: error: invalid operand for instruction
push2 %rsp, %rax

# CHECK: [[#@LINE+1]]:13: error: invalid operand for instruction
push2 %rax, %rsp

# CHECK: [[#@LINE+1]]:8: error: invalid operand for instruction
push2p %rsp, %rax

# CHECK: [[#@LINE+1]]:14: error: invalid operand for instruction
push2p %rax, %rsp

# CHECK: [[#@LINE+1]]:6: error: invalid operand for instruction
pop2 %rsp, %rax

# CHECK: [[#@LINE+1]]:12: error: invalid operand for instruction
pop2 %rax, %rsp

# CHECK: [[#@LINE+1]]:7: error: invalid operand for instruction
pop2p %rsp, %rax

# CHECK: [[#@LINE+1]]:13: error: invalid operand for instruction
pop2p %rax, %rsp

## POP2 is #UD if both destinations are the same.

# CHECK: [[#@LINE+1]]:1: error: the two destination registers must be distinct
pop2 %rax, %rax

# CHECK: [[#@LINE+1]]:1: error: the two destination registers must be distinct
pop2p %rbx, %rbx

# CHECK: [[#@LINE+1]]:1: error: the two destination registers must be distinct
pop2 %r16, %r16

.intel_syntax noprefix

# CHECK: [[#@LINE+1]]:1: error: the two destination registers must be distinct
pop2 rcx, rcx
